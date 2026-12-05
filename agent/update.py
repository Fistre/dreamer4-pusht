"""Continuous PPO over a fresh batch of imagined transitions."""

import math

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from .policy import LOG_STD_MAX, LOG_STD_MIN


def tanh_log_prob(mu, log_std, raw):
    """Log density of tanh(raw) for diagonal Gaussian raw actions."""
    noise = (raw - mu) * (-log_std).exp()
    normal = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
    log_jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
    return (normal - log_jacobian).sum(-1)


def _old_to_current_kl(old_mu, old_ls, mu, log_std):
    # The common tanh transform preserves KL. expm1 gives accuracy near zero.
    ls_delta = old_ls.double() - log_std.double()
    standardized_mean = (old_mu.double() - mu.double()) * (-log_std.double()).exp()
    return (0.5 * (standardized_mean.square() + torch.expm1(2 * ls_delta)) - ls_delta).sum(-1)


def _current_to_bc_kl(mu, log_std, bc_mu, bc_log_std):
    # The shared tanh preserves the KL of the two diagonal Gaussians.
    log_ratio = log_std.double() - bc_log_std.double()
    standardized_mean = (mu.double() - bc_mu.double()) * (-bc_log_std.double()).exp()
    mean_term = 0.5 * standardized_mean.square().sum(-1)
    scale_term = 0.5 * torch.expm1(2 * log_ratio) - log_ratio
    return mean_term + scale_term.sum(-1), mean_term


_ROW_SHAPES = {
    "h": (513,), "remaining": (), "raw": (2,), "old_logp": (),
    "old_mu": (2,), "old_ls": (2,), "advantage": (), "returns": (),
    "reward": (), "old_v": (),
}


@torch.no_grad()
def _gather_rows(rows, device, group, world_size, *, with_bc=False):
    count = len(rows["h"])
    row_shapes = _ROW_SHAPES | {"bc_mu": (2,), "bc_log_std": (2,)} if with_bc else _ROW_SHAPES
    columns = []
    for name, shape in row_shapes.items():
        value = rows[name]
        if value.shape != (count, *shape):
            raise ValueError(f"Invalid PPO {name} shape {value.shape}, expected {(count, *shape)}")
        columns.append(value.detach().to(device=device, dtype=torch.float32).reshape(count, math.prod(shape)))
    packed = torch.cat(columns, dim=1)
    if world_size > 1:
        local_count = torch.tensor([count], device=device, dtype=torch.long)
        counts = torch.empty(world_size, 1, device=device, dtype=torch.long)
        dist.all_gather(list(counts.unbind()), local_count, group=group)
        padded_count = int(counts.max())
        if padded_count == 0:
            raise ValueError("Empty PPO rollout across all ranks")
        padded = F.pad(packed, (0, 0, 0, padded_count - count))
        gathered = packed.new_empty((world_size, padded_count, packed.shape[1]))
        dist.all_gather(list(gathered.unbind()), padded, group=group)
        valid = torch.arange(padded_count, device=device)[None, :] < counts
        packed = gathered[valid]
    if len(packed) == 0:
        raise ValueError("Empty PPO rollout")
    if not torch.isfinite(packed).all():
        raise ValueError("Nonfinite PPO rollout")
    widths = [math.prod(shape) for shape in row_shapes.values()]
    return {
        name: column.reshape(len(packed), *shape)
        for (name, shape), column in zip(row_shapes.items(), packed.split(widths, dim=1), strict=True)
    }


@torch.no_grad()
def _measure_kl(heads, batch, local_indices, minibatch, group, world_size):
    total = batch["h"].new_zeros((), dtype=torch.float64)
    for idx in local_indices.split(minibatch):
        mu, log_std = heads.distribution(batch["h"][idx])
        total += _old_to_current_kl(batch["old_mu"][idx], batch["old_ls"][idx], mu, log_std).sum()
    if world_size > 1:
        dist.all_reduce(total, group=group)
    return float(total / len(batch["h"]))


def update(heads, actor_opt, value_opt, rows, *, epochs, minibatch, clip, target_kl, seed, bc_kl=0.):
    """Update from local rows with global minibatches and effective, clamped old_ls."""
    if epochs < 1 or minibatch < 1 or not 0 < clip < 1:
        raise ValueError("Invalid PPO epoch count, minibatch size, or clipping range")
    distributed = isinstance(heads, DistributedDataParallel)
    base = heads.module if distributed else heads
    group = heads.process_group if distributed else None
    world_size = dist.get_world_size(group) if distributed else 1
    rank = dist.get_rank(group) if distributed else 0
    device = next(base.parameters()).device
    if bc_kl:
        if base.scale_reference is None:
            raise ValueError("BC KL requires the frozen continuous BC actor")
        with torch.no_grad():
            bc_mu, bc_log_std = base.scale_reference(rows["h"].float())
        rows = dict(rows, bc_mu=bc_mu, bc_log_std=bc_log_std.clamp(LOG_STD_MIN, LOG_STD_MAX))
    batch = _gather_rows(rows, device, group, world_size, with_bc=bool(bc_kl))
    n = len(batch["h"])
    advantage = batch["advantage"]
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    returns = batch["returns"]
    variance = returns.var(unbiased=False)
    # The rollout values measure the fit of the value head that produced GAE.
    ev = torch.where(variance > 0, 1 - (returns - batch["old_v"]).var(unbiased=False) / variance, 0)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    local_indices = torch.arange(n, device=device)[rank::world_size]
    totals = torch.zeros(6, device=device, dtype=torch.float64)
    if bc_kl:
        bc_totals = totals.new_zeros(2)
    steps = 0
    for epoch in range(1, epochs + 1):
        permutation = torch.randperm(n, generator=generator).to(device)
        for indices in permutation.split(minibatch):
            idx = indices[rank::world_size]
            mu, log_std, value = heads(batch["h"][idx], batch["remaining"][idx])
            logp = tanh_log_prob(mu, log_std, batch["raw"][idx])
            ratio = (logp.double() - batch["old_logp"][idx]).exp()
            adv = advantage[idx]
            policy_sum = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).sum()
            value_sum = 0.5 * (value - returns[idx]).square().sum()
            actor_sum = policy_sum
            if bc_kl:
                kl, mean_term = _current_to_bc_kl(mu, log_std, batch["bc_mu"][idx], batch["bc_log_std"][idx])
                actor_sum = policy_sum + bc_kl * kl.sum()

            actor_opt.zero_grad(set_to_none=True)
            value_opt.zero_grad(set_to_none=True)
            # DDP averages rank gradients. Empty local slices still backpropagate zeros.
            ((actor_sum + value_sum) * (world_size / len(indices))).backward()
            actor_norm = nn.utils.clip_grad_norm_(base.actor.parameters(), 1.0, error_if_nonfinite=True)
            value_norm = nn.utils.clip_grad_norm_(base.value_net.parameters(), 1.0, error_if_nonfinite=True)
            actor_opt.step()
            value_opt.step()

            with torch.no_grad():
                clipped = ((ratio - 1).abs() > clip).sum()
                norm_weight = len(indices) / world_size
                totals += torch.stack((policy_sum, value_sum, clipped, logp.sum(),
                                       actor_norm * norm_weight, value_norm * norm_weight))
                if bc_kl:
                    bc_totals += torch.stack((kl.sum(), mean_term.sum()))
            steps += 1

        exact_kl = _measure_kl(base, batch, local_indices, minibatch, group, world_size)
        if not math.isfinite(exact_kl):
            raise FloatingPointError("Nonfinite PPO policy KL after epoch")
        if target_kl is not None and exact_kl > target_kl:
            break

    if world_size > 1:
        dist.all_reduce(totals, group=group)
    names = ("policy_loss", "value_loss", "clip_fraction", "logp", "actor_grad_norm", "value_grad_norm")
    stats = dict(zip(names, (totals / (n * epoch)).tolist(), strict=True))
    if bc_kl:
        if world_size > 1:
            dist.all_reduce(bc_totals, group=group)
        kl, mean_term = (bc_totals / (n * epoch)).tolist()
        stats.update(actor_loss=stats["policy_loss"] + bc_kl * kl,
                     bc_reverse_kl=kl, bc_reverse_kl_mean_term=mean_term)
    return dict(stats, exact_kl=exact_kl, explained_variance=float(ev), epochs=epoch, optimizer_steps=steps)
