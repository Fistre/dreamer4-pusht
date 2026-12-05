"""Train finite-window PPO and continuous PMPO with eight logical rollout streams."""

import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
import time

import numpy as np
import torch

from . import ppo, replay
from .policy import fingerprint, load_inputs, make_heads
from .policy_updates import pmpo_update, rollout_diagnostics, value_update
from .rollout import collect, panel, panel_metrics
from .update import update


STREAMS = 8
PER_STREAM_TRANSITIONS = 672
HORIZONS = dict(h4=4, h8=8, h16=16, h32=32, h8_ema=8, warmup=8, pmpo=8)
VALUE_WARMUP_STEPS = 1_000_000


def configure(args):
    horizon = HORIZONS[args.variant]
    profiled = args.mode == "profile"
    eval_every = STREAMS * horizon if profiled else 50_000
    default_budget = 30_000_000 if args.variant == "pmpo" else 18_000_000
    if profiled:
        default_budget = 2 * eval_every
    budget = default_budget if args.budget is None else args.budget
    if budget <= 0 or budget % eval_every:
        raise ValueError(f"The budget must be a positive multiple of {eval_every:,} effective steps")
    warmup = 0
    if args.variant == "warmup":
        warmup = eval_every if profiled else VALUE_WARMUP_STEPS
    method = "continuous PMPO, Dreamer 4 Eq. 11" if args.variant == "pmpo" else ppo.RECIPE["method"]
    per_stream = 4 if profiled else PER_STREAM_TRANSITIONS // horizon
    config = dict(ppo.RECIPE, method=method, mode=args.mode, variant=args.variant, budget=budget,
                  horizon=horizon, value_clock_divisor=horizon, logical_streams=STREAMS,
                  rollout_devices=args.rollout_devices, per_stream=per_stream,
                  global_rollout_starts=STREAMS * per_stream,
                  eval_every=eval_every, snapshot_every=eval_every if profiled else 1_000_000,
                  archive_limit=64 if profiled else None, development_starts=64 if profiled else 1024,
                  value_ema_tau_per_optimizer_step=.01 if args.variant == "h8_ema" else None,
                  value_warmup_steps=warmup)
    if args.variant == "pmpo":
        config.update(pmpo_alpha=.5, clip=None, target_old_to_new_kl=None)
    ppo.optimizer_settings(args, config)
    return config


def collect_parts(actor, value, wm, roots, generators, horizon, gap, exact, lanes, offset=0):
    parts = []
    for rank, (root_rng, action_rng, world_rng) in enumerate(generators, start=offset):
        quota = gap // STREAMS + int(rank < gap % STREAMS) if exact else lanes * horizon
        count = 0
        while count < quota:
            remaining = quota - count
            batch = min(lanes, max(1, remaining // horizon)) if exact else lanes
            window = min(horizon, remaining) if exact else horizon
            ids = torch.randint(len(roots[0]), (batch,), device=roots[0].device, generator=root_rng)
            rows, _ = collect(actor, value, wm, roots[0][ids].float(), roots[1][ids], roots[4][ids], window,
                              policy_rng=action_rng, world_rng=world_rng)
            count += len(rows["h"])
            parts.append(rows)
            if not exact:
                break
    return parts


def collect_rollouts(heads, baseline, wm, roots, generators, horizon, gap, lanes, replica, executor):
    exact = gap <= 3 * STREAMS * lanes * horizon // 2
    if replica is None:
        parts = collect_parts(heads.distribution, baseline, wm, roots, generators, horizon, gap, exact, lanes)
    else:
        other_heads, other_wm, other_roots = replica
        other_heads.actor.load_state_dict(heads.actor.state_dict())
        other_heads.value_net.load_state_dict(heads.value_net.state_dict())

        def secondary():
            with torch.cuda.device(other_roots[0].device):
                return collect_parts(other_heads.distribution, other_heads.value, other_wm, other_roots,
                                     generators[4:], horizon, gap, exact, lanes, offset=4)

        future = executor.submit(secondary)
        parts = collect_parts(heads.distribution, baseline, wm, roots, generators[:4], horizon, gap, exact, lanes)
        parts.extend({key: value.to(roots[0].device) for key, value in row.items()} for row in future.result())
    return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}


def value_ema(heads, optimizer, tau):
    ema = copy.deepcopy(heads.value_net).requires_grad_(False)
    ema_parameters = list(ema.parameters())
    online_parameters = list(heads.value_net.parameters())

    @torch.no_grad()
    def average(_optimizer, _args, _kwargs):
        torch._foreach_lerp_(ema_parameters, online_parameters, tau)

    optimizer.register_step_post_hook(average)
    return ema


def update_policy(heads, aopt, vopt, rows, args, config, iteration, critic_only):
    settings = dict(epochs=args.epochs, minibatch=args.minibatch, seed=args.seed + iteration)
    if critic_only:
        stats = value_update(heads, vopt, rows, **settings)
    elif args.variant == "pmpo":
        stats = pmpo_update(heads, aopt, vopt, rows, bc_kl=args.bc_kl, alpha=config["pmpo_alpha"], **settings)
    else:
        stats = update(heads, aopt, vopt, rows, clip=args.clip, target_kl=args.target_kl, bc_kl=args.bc_kl, **settings)
    if args.variant in ("pmpo", "warmup"):
        stats.update(rollout_diagnostics(rows))
    if args.variant == "warmup":
        stats.update(critic_warmup=critic_only, actor_effective_steps=0 if critic_only else len(rows["h"]),
                     actor_optimizer_steps=0 if critic_only else stats["optimizer_steps"],
                     value_optimizer_steps=stats["optimizer_steps"])
    return stats


@torch.no_grad()
def heldout_value(heads, wm, validation):
    frames, remaining, _, _, peak = validation
    _, action, world = ppo.rngs(frames.device, replay.VALID_SEED + 37, 0)
    rows, _ = collect(heads.distribution, heads.value, wm, frames[:128].float(), remaining[:128], peak[:128],
                      heads.value_time_scale, policy_rng=action, world_rng=world)
    target = rows["returns"]
    residual = target - rows["old_v"]
    variance = target.var(unbiased=False)
    return dict(value_holdout_mse=float(residual.square().mean()), value_holdout_rows=len(target),
                value_holdout_ev=float(1 - residual.var(unbiased=False) / variance) if variance > 0 else None)


def restore(path, config, heads, aopt, vopt, generators, ema):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    changed = sorted(key for key, value in config.items() if key != "budget" and value != state["config"].get(key))
    if changed:
        raise ValueError(f"Resume changes the saved imagination settings: {', '.join(changed)}")
    step = state["imagined_steps"]
    if state["real_training_steps"] != 0 or step % config["eval_every"] or step >= config["budget"]:
        raise ValueError("Resume requires a completed validation boundary below the requested cumulative budget")
    heads.actor.load_state_dict(state["actor"])
    heads.value_net.load_state_dict(state["value"])
    aopt.load_state_dict(state["actor_opt"])
    vopt.load_state_dict(state["value_opt"])
    if ema is not None:
        ema.load_state_dict(state["value_ema"])
    for streams, saved in zip(generators, state["worker_rng"], strict=True):
        for generator, rng_state in zip(streams, saved, strict=True):
            generator.set_state(rng_state)
    return step, state["step"], state["wall_s"]


def run(args, config, device, executor):
    began = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    config_file = out / "config.json"
    if config_file.exists() and args.resume is None:
        raise FileExistsError(f"Use a fresh output directory or explicitly resume: {out}")
    old_config = json.loads(config_file.read_text()) if config_file.exists() else None
    wm, bc, selected_step = load_inputs(device, args.joint, args.student, args.fm, args.selection)
    if selected_step != 1250:
        raise ValueError("The imagination ablations use the Agent selected at update 1250")
    student_step = (
        int(torch.load(args.student, map_location="cpu", weights_only=True, mmap=True)["step"])
        if args.mode != "profile" or args.student.stat().st_size > 64
        else 250
    )
    fingerprints = {key: fingerprint(getattr(args, key)) for key in ("joint", "student", "rows")}
    fingerprints.update({name: fingerprint(args.labels / name) for name in replay.LABEL_FILES})
    config.update(inputs=fingerprints, frames_bytes=args.frames.stat().st_size, phase2_step=selected_step, student_step=student_step)
    horizon = config["horizon"]
    heads, _, aopt, vopt = make_heads(bc, args, device, 1, horizon=horizon, reference_init=True)
    tau = config["value_ema_tau_per_optimizer_step"]
    ema = value_ema(heads, vopt, tau) if tau is not None else None
    baseline = heads.value
    if ema is not None:
        def baseline(features, remaining):
            return ema(heads.value_features(features, remaining)).squeeze(-1)

    secondary = torch.device("cuda", 1) if args.rollout_devices == 2 else None
    generators = [ppo.rngs(secondary if secondary is not None and rank >= 4 else device, args.seed, rank)
                  for rank in range(STREAMS)]
    step = iteration = 0
    elapsed = 0.
    if args.resume is not None:
        step, iteration, elapsed = restore(args.resume, config, heads, aopt, vopt, generators, ema)
        ppo.trim_to_checkpoint(out, old_config, step, iteration)
    pools = replay.load(wm, device, 0, 1, rows_path=args.rows, frames_path=args.frames,
                        labels_dir=args.labels, limit=config["archive_limit"])
    train, validation = pools[0], pools[1]
    if args.mode == "train" and (len(train[0]) != 85_469 or len(validation[0]) != 1_024):
        raise ValueError("The archived training or development start population changed")
    replica = None
    if secondary is not None:
        replica = (copy.deepcopy(heads).to(secondary), tuple(copy.deepcopy(net).to(secondary) for net in wm),
                   tuple(item.to(secondary) if torch.is_tensor(item) else item for item in train))
    bc_panel = panel(heads.scale_reference, wm, validation, replay.VALID_SEED, 0, 1, horizon=horizon)
    np.savez_compressed(out / "validation_panel.npz", frames=validation[2], episodes=validation[3], bc=bc_panel)
    config_file.write_text(json.dumps(config, indent=2) + "\n")
    if step == 0:
        ppo.emit(out / "metrics.jsonl", dict(step=0, imagined_steps=0, wall_s=0.,
                                           **panel_metrics(bc_panel, bc_panel, validation[3])))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        if secondary is not None:
            torch.cuda.reset_peak_memory_stats(secondary)
    budget, eval_every = config["budget"], config["eval_every"]
    while step < budget:
        boundary = min(budget, (step // eval_every + 1) * eval_every)
        critic_only = step < config["value_warmup_steps"]
        if critic_only:
            boundary = min(boundary, config["value_warmup_steps"])
        iteration += 1
        before = time.monotonic()
        rows = collect_rollouts(heads, baseline, wm, train, generators, horizon, boundary - step,
                                config["per_stream"], replica, executor)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        collected = time.monotonic()
        stats = update_policy(heads, aopt, vopt, rows, args, config, iteration, critic_only)
        n = len(rows["h"])
        step += n
        if step > boundary:
            raise ValueError("Effective-step budget exceeded")
        ppo.emit(out / "train.jsonl", dict(**stats, step=iteration, imagined_steps=step, effective_steps=n,
                                          collect_s=collected - before, update_s=time.monotonic() - collected,
                                          wall_s=elapsed + time.monotonic() - began, real_training_steps=0))
        if step != boundary:
            continue
        if critic_only and (aopt.state or any(not torch.equal(a, b) for a, b in
                            zip(heads.actor.parameters(), heads.scale_reference.parameters(), strict=True))):
            raise RuntimeError("Actor or its optimizer changed during value warmup")
        result = panel(heads.actor, wm, validation, replay.VALID_SEED, 0, 1, horizon=horizon)
        metrics = panel_metrics(result, bc_panel, validation[3])
        if args.variant in ("pmpo", "warmup"):
            metrics.update(heldout_value(heads, wm, validation))
        wall_s = elapsed + time.monotonic() - began
        ppo.emit(out / "metrics.jsonl", dict(**metrics, step=iteration, imagined_steps=step, wall_s=wall_s))
        np.savez_compressed(out / f"validation_{step:07}.npz", policy=result)
        lean = dict(config=config, actor=heads.actor.state_dict(), imagined_steps=step, step=iteration, wall_s=wall_s)
        full = dict(**lean, value=heads.value_net.state_dict(), actor_opt=aopt.state_dict(), value_opt=vopt.state_dict(),
                    worker_rng=[[generator.get_state() for generator in streams] for streams in generators],
                    real_training_steps=0)
        if ema is not None:
            full["value_ema"] = ema.state_dict()
        ppo.save_recovery(out, full, lean, step % config["snapshot_every"] == 0 or step == budget)
        print(json.dumps(dict(**metrics, imagined_steps=step)), flush=True)
    if args.mode == "profile":
        frozen = (*wm, heads.scale_reference) if ema is None else (*wm, heads.scale_reference, ema)
        if any(p.grad is not None for net in frozen for p in net.parameters()):
            raise ValueError("A frozen model received gradients")
        profile = dict(final_steps=step, logical_streams=STREAMS, wall_s=time.monotonic() - began)
        if device.type == "cuda":
            profile["peak_reserved_mib"] = [torch.cuda.max_memory_reserved(i) // 2**20
                                            for i in range(args.rollout_devices)]
        (out / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")


def main():
    parser = ppo.input_parser(__doc__)
    parser.add_argument("variant", choices=HORIZONS)
    parser.add_argument("--budget", type=int, help="Cumulative effective transitions (train: 18M PPO, 30M PMPO)")
    parser.add_argument("--rollout-devices", type=int, choices=(1, 2), default=1,
                        help="Visible CUDA devices for collection (two are supported for PMPO)")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        parser.error("Run a single Python process, without distributed launch")
    if args.rollout_devices == 2 and args.variant != "pmpo":
        parser.error("Two-device collection is supported for PMPO")
    ppo.resolve_inputs(args)
    try:
        config = configure(args)
    except ValueError as exc:
        parser.error(str(exc))
    if torch.cuda.device_count() < args.rollout_devices:
        parser.error(f"The requested collection needs {args.rollout_devices} visible CUDA device(s)")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    with ThreadPoolExecutor(max_workers=1) if args.rollout_devices == 2 else nullcontext() as executor:
        run(args, config, device, executor)


if __name__ == "__main__":
    main()
