"""Single-learner policy updates for the imagination ablations."""

import math

import torch
from torch.nn.utils import clip_grad_norm_

from .policy import LOG_STD_MAX, LOG_STD_MIN
from .update import _current_to_bc_kl, _gather_rows, _measure_kl, tanh_log_prob


def sign_weights(advantage, alpha):
    positive = advantage >= 0
    negative = ~positive
    # Use rollout-wide group counts so a minibatch estimates the same objective.
    return advantage.numel() * (
        (1 - alpha) * negative / negative.sum().clamp_min(1)
        - alpha * positive / positive.sum().clamp_min(1)
    )


def pmpo_update(heads, actor_opt, value_opt, rows, *, epochs, minibatch, seed, bc_kl, alpha):
    """Dreamer 4's sign objective with continuous tanh actions and finite MC returns."""
    if epochs < 1 or minibatch < 1 or not 0 <= alpha <= 1 or bc_kl < 0:
        raise ValueError("Invalid PMPO update settings")
    prior = heads.scale_reference
    if prior is None or any(p.requires_grad for p in prior.parameters()):
        raise ValueError("PMPO requires the frozen BC prior")
    device = next(heads.parameters()).device
    with torch.no_grad():
        prior_mu, prior_ls = prior(rows["h"].float())
    batch = _gather_rows(dict(rows, bc_mu=prior_mu, bc_log_std=prior_ls.clamp(LOG_STD_MIN, LOG_STD_MAX)),
                         device, None, 1, with_bc=True)
    advantage = batch["advantage"]
    weights = sign_weights(advantage, alpha)
    returns = batch["returns"]
    n = len(advantage)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    steps = 0
    for _ in range(epochs):
        order = torch.randperm(n, generator=generator).to(device)
        for idx in order.split(minibatch):
            mu, log_std, value = heads(batch["h"][idx], batch["remaining"][idx])
            logp = tanh_log_prob(mu, log_std, batch["raw"][idx])
            policy_loss = (weights[idx] * logp).mean()
            kl, _ = _current_to_bc_kl(mu, log_std, batch["bc_mu"][idx], batch["bc_log_std"][idx])
            prior_loss = kl.mean()
            value_loss = 0.5 * (value - returns[idx]).square().mean()
            actor_opt.zero_grad(set_to_none=True)
            value_opt.zero_grad(set_to_none=True)
            (policy_loss + bc_kl * prior_loss + value_loss).backward()
            actor_norm = clip_grad_norm_(heads.actor.parameters(), 1.0, error_if_nonfinite=True)
            value_norm = clip_grad_norm_(heads.value_net.parameters(), 1.0, error_if_nonfinite=True)
            actor_opt.step()
            value_opt.step()
            with torch.no_grad():
                totals += len(idx) * torch.stack((policy_loss, prior_loss, value_loss, actor_norm, value_norm))
            steps += 1
    exact_kl = _measure_kl(heads, batch, torch.arange(n, device=device), minibatch, None, 1)
    if not math.isfinite(exact_kl):
        raise FloatingPointError("Nonfinite PMPO policy KL after update")
    names = ("policy_loss", "bc_reverse_kl", "value_loss", "actor_grad_norm", "value_grad_norm")
    stats = dict(zip(names, (totals / (n * epochs)).tolist(), strict=True))
    return dict(**stats, actor_loss=stats["policy_loss"] + bc_kl * stats["bc_reverse_kl"],
                exact_kl=exact_kl, positive_count=int((advantage >= 0).sum()), negative_count=int((advantage < 0).sum()),
                optimizer_steps=steps, epochs=epochs)


def value_update(heads, value_opt, rows, *, epochs, minibatch, seed):
    if epochs < 1 or minibatch < 1:
        raise ValueError("Invalid value update epoch count or minibatch size")
    device = next(heads.value_net.parameters()).device
    batch = _gather_rows(rows, device, None, 1)
    returns = batch["returns"]
    n = len(returns)
    variance = returns.var(unbiased=False)
    residual_variance = (returns - batch["old_v"]).var(unbiased=False)
    ev = torch.where(variance > 0, 1 - residual_variance / variance, 0)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    steps = 0
    for _ in range(epochs):
        order = torch.randperm(n, generator=generator).to(device)
        for idx in order.split(minibatch):
            value = heads.value(batch["h"][idx], batch["remaining"][idx])
            value_sum = 0.5 * (value - returns[idx]).square().sum()
            value_opt.zero_grad(set_to_none=True)
            (value_sum * (1 / len(idx))).backward()
            norm = clip_grad_norm_(heads.value_net.parameters(), 1.0, error_if_nonfinite=True)
            value_opt.step()
            with torch.no_grad():
                totals += torch.stack((value_sum, norm * len(idx)))
            steps += 1
    loss, norm, explained = torch.cat((totals / (n * epochs), ev[None])).tolist()
    return dict(value_loss=loss, value_grad_norm=norm, explained_variance=explained,
                epochs=epochs, optimizer_steps=steps)


@torch.no_grad()
def rollout_diagnostics(rows):
    residual = rows["returns"].float() - rows["old_v"].float()
    advantage = rows["advantage"].float()
    mse, mean, std, abs_mean = torch.stack((residual.square().mean(), advantage.mean(),
                                           advantage.std(unbiased=False), advantage.abs().mean())).tolist()
    return dict(value_mc_mse=mse, advantage_mean=mean, advantage_std=std, advantage_abs_mean=abs_mean)
