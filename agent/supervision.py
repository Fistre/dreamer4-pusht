"""Shared trajectory windows and joint flow-matching and Agent CLS objectives."""
import copy
import math

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from data.targets import JointTargets, archived_peak_ranks
from world.data import Replay
from world.model import IDM
from world.train import action_loss, corrupt, load

from .model import AgentTeacher, actor_head, continue_head, project_offsets, reward_head, twohot_encode


def coverage_bins(values, kinds):
    buckets = np.full(kinds.shape, -1, dtype=np.int8)
    exact = kinds == 1
    if np.any(~np.isfinite(values[exact]) | (values[exact] < 0) | (values[exact] > .95)):
        raise ValueError("Unexpected exact training coverage outside [0,.95]")
    edges = (np.arange(1, 20) / 20).astype(values.dtype)
    positive = exact & (values > 0)
    buckets[exact & ~positive] = 0
    buckets[positive] = 1 + np.searchsorted(edges, values[positive], side="left")
    buckets[kinds == 2] = 20
    return buckets


def continuous_nll(mu, raw_log_std, action, mask):
    """Per-coordinate exact tanh-Gaussian NLL. Only valid actions enter atanh."""
    action = torch.where(mask[..., None], action, 0.).double()
    pre_tanh = action.atanh().float()
    jacobian = torch.log1p(-action.square()).float()
    log_std = raw_log_std.float().clamp(-5., 2.)
    nll = .5 * ((pre_tanh - mu.float()) * (-log_std).exp()).square() + log_std
    return nll + .5 * math.log(2 * math.pi) + jacobian


def coverage_loss(logits, labels):
    kind = labels["coverage_kind"]
    pred = logits.flatten().float().sigmoid()
    ref = torch.where(kind == 1, labels["coverage"], .95)
    residual = torch.where(kind == 1, ref - pred, F.relu(ref - pred))
    crossing = F.binary_cross_entropy_with_logits((pred - .95) / .01, (kind == 2).float(), reduction="none")
    return (labels["coverage_weight"] * (residual.square() + .005 * crossing)).sum()


def transform_action(action, group):
    # Geometry.actions uses x right / y down, image rot90 then horizontal flip.
    x, y = action.unbind(-1)
    shape = (len(group),) + (1,) * (x.ndim - 1)
    rot = (group % 4).reshape(shape)
    mirror = (group >= 4).reshape(shape)
    a = torch.where(rot % 2 == 0, x, y)
    b = torch.where(rot % 2 == 0, y, x)
    a = torch.where((rot >= 2) ^ mirror, -a, a)
    b = torch.where((rot == 1) | (rot == 2), -b, b)
    return torch.stack((a, b), -1)


class Dataset:
    """Each sampled decision includes its arrival targets and valid four-action successor."""

    def __init__(self, device, path, peak_ranks, continuous, cache=None):
        self.path = path
        self.device = device
        self.data = replay = Replay(path)
        self.pixels = torch.from_numpy(replay.frames).to(device)
        del replay.frames
        with np.load(path / "rows.npz", allow_pickle=False) as rows:
            self.targets = JointTargets(rows, recovered=archived_peak_ranks(peak_ranks))
            bc, cut = rows["bc"], rows["collection_cut"]
        self.end = (replay.chains[:, 1] == len(replay.obs)) | cut
        self.valid4 = replay.chains[:, -1] < len(replay.obs)
        ids4 = np.flatnonzero(self.valid4)
        self.valid4[ids4] &= ~cut[replay.chains[ids4, :3]].any(1)
        self.validation = np.flatnonzero((replay.split == 1) & bc)
        train = replay.single[0]
        self.demo_count = int(bc[train].sum())
        arrival = self.targets.get(train, arrival=True)
        rewards = arrival["reward"][:, 0]
        known = arrival["reward_mask"][:, 0]
        self.known_reward = int(known.sum())
        self.positive_reward = int((known & (rewards > 0)).sum())
        if not self.positive_reward:
            raise ValueError("No verified positive reward in the training split")

        self.continuous = continuous
        if continuous:
            frames = np.r_[replay.obs[train], replay.nxt[train[self.end[train]]]]
            self.buckets = np.full(replay.coverage_kind.shape, -1, dtype=np.int8)
            self.buckets[frames] = coverage_bins(replay.coverage[frames], replay.coverage_kind[frames])
            buckets = self.buckets[frames]
            counts = np.bincount(buckets[buckets >= 0], minlength=21)
            if len(counts) != 21 or np.any(counts == 0):
                raise ValueError(f"Missing coverage stratum: {counts}")
            self.weights = len(train) / (21 * counts)
            self.coverage_balance = dict(counts=counts.tolist(), weights=self.weights.tolist(),
                                         decisions=len(train), epoch_frames=len(frames),
                                         unknown=int((buckets < 0).sum()))

        self.views = None
        if cache is not None:
            ids = np.load(cache / "train_frame_ids.npy", mmap_mode="r")
            if not np.array_equal(ids, np.union1d(replay.obs[train], replay.nxt[train])):
                raise ValueError("Augmented cache must index exactly the sorted unique training frames")
            self.lookup = np.full(len(self.pixels), -1, np.int64)
            self.lookup[ids] = np.arange(len(ids))
            self.views = [None]
            for group in range(1, 8):
                view = np.load(cache / f"view_{group}.npy", mmap_mode="r")
                if view.shape != (len(ids), *self.pixels.shape[1:]) or view.dtype != np.float16:
                    raise ValueError("Expected independently encoded FP16 Wan latents for each view")
                self.views.append(view)

    def frame(self, ids):
        return self.pixels[torch.as_tensor(ids, device=self.device)].float()

    def gather(self, frames, groups):
        if not len(frames):
            return self.frame(frames)
        idx = self.lookup[frames]
        if np.any(idx < 0):
            raise ValueError("Augmented training requested a held-out frame")
        identity = np.flatnonzero(groups == 0)
        dst = torch.empty((len(frames), *self.pixels.shape[1:]), device=self.device, dtype=self.pixels.dtype)
        dst[torch.as_tensor(identity, device=self.device)] = self.pixels[torch.as_tensor(frames[identity], device=self.device)]
        positions = np.flatnonzero(groups != 0)
        host = np.empty((len(positions), *self.pixels.shape[1:]), dtype=np.float16)
        for group in range(1, 8):
            take = np.flatnonzero(groups[positions] == group)
            if len(take):
                host[take] = self.views[group][idx[positions[take]]]
        dst[torch.as_tensor(positions, device=self.device)] = torch.from_numpy(host).to(self.device)
        return dst.float()

    def batch(self, ids, groups=None):
        replay = self.data
        ends = self.end[ids]
        valid = np.flatnonzero(self.valid4[ids])
        four = replay.chains[ids[valid]]
        frames = np.r_[replay.obs[ids], replay.nxt[ids[ends]]]
        next_ids, four_ids = replay.nxt[ids], replay.nxt[four[:, -1]]

        def tensor(value):
            return torch.as_tensor(value, device=self.device)

        decision = self.targets.get(ids)
        arrival = self.targets.get(ids[ends], arrival=True)
        labels = {key: tensor(np.concatenate((values, arrival[key]))) for key, values in decision.items()}
        actions, actions4 = tensor(replay.actions[ids, None]), tensor(replay.actions[four])
        if groups is None:
            z, real, target4 = self.frame(frames), self.frame(next_ids), self.frame(four_ids)
        else:
            frame_groups = np.r_[groups, groups[ends]]
            images = self.gather(np.r_[frames, next_ids, four_ids], np.r_[frame_groups, groups, groups[valid]])
            z, real, target4 = images.split([len(frames), len(ids), len(valid)])
            labels["action"] = transform_action(labels["action"], tensor(frame_groups))
            actions = transform_action(actions, tensor(groups))
            actions4 = transform_action(actions4, tensor(groups[valid]))
        if self.continuous:
            bucket = self.buckets[frames]
            labels["coverage_weight"] = tensor(np.where(bucket >= 0, self.weights[bucket], 0).astype(np.float32))
            labels["coverage_kind"] = tensor(replay.coverage_kind[frames])
            labels["coverage"] = tensor(np.where(bucket >= 0, replay.coverage[frames], 0).astype(np.float32))
        return z, real, actions, tensor(valid), target4, actions4, labels


def global_sum(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


class Joint(nn.Module):
    def __init__(self, aux, continuous=False, fm=None, warmup=None, actor=None, probe=None):
        super().__init__()
        self.continuous = continuous
        self.teacher = AgentTeacher()
        if continuous:
            from .policy import ContinuousActor
            self.actor = ContinuousActor()
        else:
            self.actor = actor_head()
        self.reward, self.cont = reward_head(), continue_head()
        self.idm = IDM().requires_grad_(False)
        if continuous:
            self.coverage = nn.Linear(512, 1)
        self.idm.load_state_dict(load(aux)["idm"])
        if fm is not None:
            mismatch = self.teacher.load_state_dict(load(fm)["model"], strict=False)
            if mismatch.unexpected_keys or set(mismatch.missing_keys) != {"agent_cls", "agent_norm.weight"}:
                raise ValueError(f"Unexpected pretrained flow-matching teacher weights: {mismatch}")
        if warmup is not None:
            previous, prior, linear = load(warmup), load(actor), load(probe)
            if linear["split"] != 0 or linear["teacher"]["step"] != previous["step"] or (
                prior["phase2_step"] != previous["step"]
            ):
                raise ValueError("Both initializers must come from the same selected warm-up teacher")
            self.teacher.load_state_dict(previous["teacher"])
            self.reward.load_state_dict(previous["reward"])
            self.cont.load_state_dict(previous["continue"])
            self.actor.load_state_dict(prior["actor"])
            self.coverage.load_state_dict({key: linear[key] for key in ("weight", "bias")})
        if continuous:
            self.actor_aux = nn.ModuleList(copy.deepcopy(self.actor.out) for _ in range(8))
        self.register_buffer("rms", torch.ones(5 if continuous else 4))

    def action_offsets(self, h):
        h = self.actor.h[0](self.actor.trunk(h))
        for layer in self.actor.h[1:]:
            h = h + layer(h)
        heads = [self.actor.out, *self.actor_aux]
        pred = F.linear(h, torch.cat([m.weight for m in heads]), torch.cat([m.bias for m in heads]))
        return pred.reshape(len(h), 9, 4).float().chunk(2, dim=-1)

    def forward(self, batch):
        frames, real, actions, valid, target4, actions4, labels = batch
        kv, h = self.teacher.agent_context(frames)
        n = len(real)
        image = frames[:n]
        kv = [(k[:n], v[:n]) for k, v in kv]
        t, noisy, target = corrupt(real)
        one = F.mse_loss(self.teacher.velocity(kv, noisy, t, actions), target)
        pred = self.teacher.generate(kv, actions, torch.randn_like(image))
        inverse = action_loss(self.idm, image, real, pred, actions)
        four = one.new_zeros(())
        if len(valid):
            kv4 = [(k.index_select(0, valid), v.index_select(0, valid)) for k, v in kv]
            t, noisy, target = corrupt(target4)
            four = F.mse_loss(self.teacher.velocity(kv4, noisy, t, actions4), target)
        dyn = (one + .1 * inverse) * n + .25 * four * len(valid)

        if self.continuous:
            bc = continuous_nll(*self.action_offsets(h), labels["action"], labels["action_mask"]).mean(-1)
        else:
            logits = project_offsets(self.actor, h).unflatten(-1, (2, 41))
            action = self.actor._nearest_bin(labels["action"])
            bc = -logits.log_softmax(-1).gather(-1, action[..., None]).squeeze(-1).sum(-1)
        logits = project_offsets(self.reward, h)
        reward = -(twohot_encode(labels["reward"].float(), self.reward.bins_symlog) * logits.log_softmax(-1)).sum(-1)
        cont = F.binary_cross_entropy_with_logits(project_offsets(self.cont, h).squeeze(-1),
                                                  1 - labels["done"], reduction="none")
        mask = torch.stack([labels[key] for key in ("action_mask", "reward_mask", "done_mask")])
        world = dist.get_world_size() if dist.is_initialized() else 1
        denom = global_sum(torch.cat((mask.sum(1).flatten(), mask.new_tensor([n], dtype=torch.long))).float())
        aux = ((torch.stack((bc, reward, cont)) * mask).sum(1) * world / denom[:-1].reshape(3, 9).clamp_min(1)).sum(1)
        terms = [(dyn.reshape(1) * world / denom[-1]), aux]
        if self.continuous:
            cov = coverage_loss(self.coverage(h), labels)
            terms.append(cov.reshape(1) * world / denom[-1])
        terms = torch.cat(terms)
        raw = global_sum(terms.detach().clone()).div_(world)
        self.rms.mul_(.99).addcmul_(raw, raw, value=.01)
        return (terms / (self.rms + 1e-8).sqrt()).sum(), raw

    def checkpoint(self):
        modules = dict(teacher=self.teacher, actor=self.actor, reward=self.reward,
                       **{"continue": self.cont})
        state = {key: module.state_dict() for key, module in modules.items()}
        if self.continuous:
            state.update(actor_aux=self.actor_aux.state_dict(), coverage=self.coverage.state_dict(),
                         rms_sq5=self.rms.detach().clone())
        return state

    def restore(self, state):
        for key in ("teacher", "actor", "reward", "continue"):
            module = self.cont if key == "continue" else getattr(self, key)
            module.load_state_dict(state[key])
        if self.continuous:
            self.actor_aux.load_state_dict(state["actor_aux"])
            self.coverage.load_state_dict(state["coverage"])
            self.rms.copy_(state["rms_sq5"])
