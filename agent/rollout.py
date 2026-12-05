"""Finite-window collection with positive coverage-record increments and strict successor success."""
import numpy as np
import torch
import torch.distributed as dist

from .policy import HORIZON, agent_context
from .update import tanh_log_prob

BATCH = 64


def record_step(coverage, previous, remaining):
    if not torch.isfinite(coverage).all():
        raise FloatingPointError("Nonfinite successor coverage")
    reward = (coverage - previous).clamp_min(0.)
    hit = coverage > .95
    left = remaining - 1
    return reward, hit, left, ~hit & (left > 0)


@torch.no_grad()
def collect(actor, value, wm, z, remaining, initial_peak, horizon, *,
            policy_rng=None, world_rng=None, tape=None,
            gamma=1.0, gae_lambda=1.0, bootstrap=False):
    """Training samples Gaussian actions. Evaluation supplies one indexed world-noise tape."""
    teacher, student, probe = wm
    sample = tape is None
    use_bootstrap = bool(sample and bootstrap)
    batch = len(z)
    ids = torch.arange(batch, device=z.device)
    rewards = z.new_zeros((horizon, batch))
    if use_bootstrap:
        values = z.new_zeros((horizon + 1, batch))
        nonterminal = z.new_zeros((horizon, batch))
        valid_mask = torch.zeros((horizon, batch), device=z.device, dtype=torch.bool)
        clock = remaining.clone()
    else:
        clock = remaining.clamp_max(horizon)
    peak = initial_peak.clone()
    hit = torch.zeros(batch, device=z.device, dtype=torch.bool)
    ticks = torch.zeros_like(hit, dtype=torch.long)
    fields, flat = [], []
    kv, h = agent_context(teacher, z)
    for t in range(horizon):
        features = torch.cat((h, peak[ids, None]), dim=-1)
        mu, log_std = actor(features)
        if sample:
            noise = torch.randn(mu.shape, device=z.device, dtype=mu.dtype, generator=policy_rng)
            raw = mu + log_std.exp() * noise
            action = raw.tanh()
            if use_bootstrap:
                v_t = value(features, clock)
                values[t, ids] = v_t
                valid_mask[t, ids] = True
            fields.append((features, clock, raw, tanh_log_prob(mu, log_std, raw), mu, log_std))
            flat.append(t * batch + ids)
            eps = torch.randn((len(ids), *z.shape[1:]), device=z.device, dtype=z.dtype, generator=world_rng)
        else:
            action = mu.tanh()
            eps = tape[t, ids]
        with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=z.is_cuda):
            next_z = student.generate(kv, action, eps)
        kv, h = agent_context(teacher, next_z)
        coverage = probe(h).flatten().sigmoid()
        if coverage.shape != ids.shape:
            raise ValueError("Expected one post-action CLS coverage per live start")
        reward, success, clock, live = record_step(coverage, peak[ids], clock)
        rewards[t, ids] = reward
        peak[ids] = torch.maximum(peak[ids], coverage)
        hit[ids] = success
        ticks[ids] += 1
        if use_bootstrap:
            nonterminal[t, ids] = live.float()
        if t + 1 == horizon:
            if use_bootstrap:
                boot_features = torch.cat((h, peak[ids, None]), dim=-1)
                v_boot = value(boot_features, clock)
                values[horizon, ids] = torch.where(live, v_boot, torch.zeros_like(v_boot))
            break
        keep = live.nonzero(as_tuple=True)[0]
        if not len(keep):
            break
        if len(keep) < len(ids):
            ids, h, clock = ids[keep], h[keep], clock[keep]
            kv = [(k[keep], v[keep]) for k, v in kv]
    outcomes = torch.stack((rewards.sum(0), peak, hit.float(), ticks.float()), dim=1)
    if not sample:
        return None, outcomes
    selected = torch.cat(flat)
    cols = ("h", "remaining", "raw", "old_logp", "old_mu", "old_ls")
    rows = {key: torch.cat(arr) for key, arr in zip(cols, zip(*fields), strict=True)}
    rows["reward"] = rewards.flatten()[selected]
    if use_bootstrap:
        advantages = z.new_zeros((horizon, batch))
        gae = z.new_zeros(batch)
        for t in range(horizon - 1, -1, -1):
            delta = rewards[t] + gamma * nonterminal[t] * values[t + 1] - values[t]
            gae = delta + gamma * gae_lambda * nonterminal[t] * gae
            gae = torch.where(valid_mask[t], gae, torch.zeros_like(gae))
            advantages[t] = gae
        returns_grid = advantages + values[:horizon]
        rows["returns"] = returns_grid.flatten()[selected]
        rows["old_v"] = values[:horizon].flatten()[selected]
        rows["advantage"] = advantages.flatten()[selected]
    else:
        rows["returns"] = rewards.flip(0).cumsum(0).flip(0).flatten()[selected]
        rows["old_v"] = value(rows["h"], rows["remaining"])
        rows["advantage"] = rows["returns"] - rows["old_v"]
    return rows, outcomes


@torch.no_grad()
def panel(actor, wm, roots, seed, rank, size, *, horizon=HORIZON):
    frames, remaining = roots[:2]
    outcomes = frames.new_zeros((len(frames), 4), dtype=torch.float32)
    for group in range(rank, (len(frames) + BATCH - 1) // BATCH, size):
        sl = slice(group * BATCH, (group + 1) * BATCH)
        z = frames[sl].float()
        rng = torch.Generator(device=z.device).manual_seed(seed + group)
        tape = torch.randn((horizon, *z.shape), device=z.device, dtype=z.dtype, generator=rng)
        _, outcomes[sl] = collect(actor, None, wm, z, remaining[sl], roots[4][sl], horizon, tape=tape)
    if size > 1:
        dist.all_reduce(outcomes)
    if not torch.isfinite(outcomes).all() or not ((outcomes[:,3] >= 1) & (outcomes[:,3] <= horizon)).all():
        raise ValueError("Missing or invalid model validation outcome")
    return outcomes.cpu().numpy()


def panel_metrics(observed, bc, episodes):
    if observed.shape != bc.shape or observed.shape != (len(episodes), 4):
        raise ValueError("Expected paired return, peak coverage, success and duration")
    delta = observed[:,0].astype(np.float64) - bc[:,0]
    _, group = np.unique(episodes, return_inverse=True)
    sums, counts = np.bincount(group, weights=delta), np.bincount(group)
    draws = np.random.default_rng(26090437).integers(len(counts), size=(4000, len(counts)))
    ci = np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [.025, .975])
    return dict(starts=len(bc), mean_return=float(observed[:,0].mean()), bc_return=float(bc[:,0].mean()),
                return_delta=float(delta.mean()), return_delta_ci95=ci.tolist(),
                mean_peak=float(observed[:,1].mean()), hit95=int(observed[:,2].sum()),
                bc_hit95=int(bc[:,2].sum()), bc_mean_peak=float(bc[:,1].mean()),
                mean_steps=float(observed[:,3].mean()))
