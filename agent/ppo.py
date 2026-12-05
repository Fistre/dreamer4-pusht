"""Train continuous PPO on finite H8 rollouts from the frozen PushT DMD."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from . import replay
from .policy import HORIZON, fingerprint, load_inputs, make_heads
from .rollout import collect, panel, panel_metrics
from .update import update


RECIPE = dict(
    method="continuous PPO, on-policy DMD",
    horizon=HORIZON,
    seed=125011,
    fixed_exploration_bc_scale=0.5,
    finite_window=False,
    value_clock="episode decisions remaining / 300",
    actor_lr=1e-5,
    value_lr=1e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip=0.2,
    target_old_to_new_kl=0.015,
    epochs=3,
    global_minibatch=1024,
    bc_kl=0.3,
    bc_kl_direction="current to frozen BC",
    bc_kl_prior_scale="original BC log_std clamped to [-5, 2]",
    entropy_bonus=0.0,
    reward="max(0,post_step_CLS_coverage-pre_action_episode_record)",
    success="post_step_CLS_coverage > 0.95",
    reward_on_success="same incremental rule",
    horizon_bootstrap=True,
    record="causal maximum of frozen visual predictions including reset",
    real_training_steps=0,
)
LEGACY_INPUT_KEYS = ("phase2_step", "phase2_sha256", "student_step")


def emit(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def save(path, state):
    tmp = path.with_suffix(".pending")
    torch.save(state, tmp)
    tmp.replace(path)


def save_recovery(out, full, lean, snapshot):
    save(out / "latest.pt", full)
    if snapshot:
        step = full["imagined_steps"]
        save(out / f"actor_{step:07}.pt", lean)
        recovery = out / f"recovery_{step:07}.pt"
        pending = recovery.with_suffix(".pending")
        pending.unlink(missing_ok=True)
        os.link(out / "latest.pt", pending)
        pending.replace(recovery)


def synced_time(device, size):
    torch.cuda.synchronize(device)
    if size > 1:
        dist.barrier(device_ids=[device.index])
    return time.monotonic()


def rngs(device, seed, rank):
    return tuple(torch.Generator(device=device).manual_seed(seed + j * 200003 + rank * 1009)
                 for j in (1, 2, 3))


def saved_rngs(generators, rank, size):
    local = [g.get_state().cpu() for g in generators]
    if size == 1:
        return [local]
    states = [None] * size if rank == 0 else None
    dist.gather_object(local, states, dst=0)
    return states


def one_update(heads, model, opts, wm, roots, generators, distance, iteration, args, rank, size, device):
    batch = args.per_rank
    chunk = min(batch, 192)
    h_cfg = args.horizon
    exact = distance <= 3 * size * batch * h_cfg // 2
    quota = distance // size + int(rank < distance % size) if exact else batch * h_cfg
    rows_list = []
    n = 0
    totals = torch.zeros(8, dtype=torch.float64, device=device)
    before = synced_time(device, size)
    while n < quota:
        todo = quota - n
        remaining_starts = max(1, batch - int(totals[1].item()))
        lanes = min(chunk, max(1, todo // h_cfg)) if exact else min(chunk, remaining_starts)
        horizon = min(h_cfg, todo) if exact else h_cfg
        pos = torch.randint(len(roots[0]), (lanes,), device=device, generator=generators[0])
        rows, outcomes = collect(heads.distribution, heads.value, wm, roots[0][pos].float(), roots[1][pos], roots[4][pos],
                                 horizon, policy_rng=generators[1], world_rng=generators[2],
                                 gamma=args.gamma, gae_lambda=args.gae_lambda, bootstrap=args.horizon_bootstrap)
        count = len(rows["h"])
        n += count
        totals[0] += count
        totals[1] += lanes
        totals[2] += outcomes[:, 0].double().sum()
        totals[3] += outcomes[:, 2].sum()
        totals[7] += outcomes[:, 1].double().sum()
        if horizon == h_cfg:
            totals[4] += lanes
            totals[5] += outcomes[:, 0].double().sum()
            totals[6] += outcomes[:, 2].sum()
        rows_list.append(rows)
        if not exact and int(totals[1].item()) >= batch:
            break
    rows = rows_list[0] if len(rows_list) == 1 else {k: torch.cat([r[k] for r in rows_list]) for k in rows_list[0]}
    if size > 1:
        dist.all_reduce(totals)
    collected = synced_time(device, size)
    stats = update(model, *opts, rows, epochs=args.epochs, minibatch=args.minibatch, clip=args.clip,
                   target_kl=args.target_kl, seed=args.seed + iteration, bc_kl=args.bc_kl)
    ended = synced_time(device, size)
    n, starts, points, hits, full_starts, full_return, full_hits, peak_sum = totals.tolist()
    return dict(**stats, effective_steps=int(n), starts=int(starts), hits=int(hits),
                hit95=int(hits), mean_peak=peak_sum/starts, reward_per_start=points/starts, reward_per_step=points/n,
                full_h8_starts=int(full_starts), full_h8_hits=int(full_hits),
                full_h8_return=full_return/full_starts if full_starts else None, collect_s=collected-before,
                update_s=ended-collected, wm_steps_s=n/(collected-before), learning_steps_s=n/(ended-before))


def restore(path, cfg, heads, optimizers, generators, rank):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    original = ck["config"]
    keys = set(RECIPE) | {"mode", "world_size", "per_rank", "eval_every", *LEGACY_INPUT_KEYS}
    if "inputs" in original:
        keys.update(("inputs", "development_starts", "snapshot_every", "profile_limit"))
    changed = sorted(k for k in keys if cfg[k] != original.get(k))
    if changed:
        raise ValueError(f"Resume changes the saved PPO settings: {', '.join(changed)}")
    if ck["real_training_steps"] != 0 or ck["imagined_steps"] % cfg["eval_every"]:
        raise ValueError("Expected a completed evaluation-boundary checkpoint with zero real training steps")
    if len(ck["worker_rng"]) != cfg["world_size"] or any(len(states) != 3 for states in ck["worker_rng"]):
        raise ValueError("Recovery requires the three original random streams on each rank")
    heads.actor.load_state_dict(ck["actor"])
    heads.value_net.load_state_dict(ck["value"])
    for optimizer, key in zip(optimizers, ("actor_opt", "value_opt"), strict=True):
        optimizer.load_state_dict(ck[key])
    for generator, state in zip(generators, ck["worker_rng"][rank], strict=True):
        generator.set_state(state)
    return ck["imagined_steps"], ck["step"], ck["wall_s"]


def trim_to_checkpoint(out, old_cfg, step, iteration):
    for name in ("train.jsonl", "metrics.jsonl"):
        path = out / name
        if not path.exists():
            continue
        rows = [(line, json.loads(line)) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]
        if any((row["imagined_steps"], row["step"]) == (step, iteration) for _, row in rows):
            kept = [line for line, row in rows if row["imagined_steps"] <= step]
            tmp = path.with_suffix(".pending")
            tmp.write_bytes(b"".join(kept))
            tmp.replace(path)
        elif old_cfg is not None and rows:
            raise ValueError(f"Output log {path} belongs to a different PPO trajectory")


def run(args, rank, size, device):
    started = time.monotonic()
    out = args.out
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    if size > 1:
        dist.barrier(device_ids=[device.index])
    config_file = out / "config.json"
    if config_file.exists() and args.resume is None:
        raise FileExistsError(f"Use a fresh output directory or explicitly resume: {out}")
    old_cfg = json.loads(config_file.read_text()) if config_file.exists() else None
    wm, bc, selected_step = load_inputs(device, args.joint, args.student, args.fm, args.selection)
    if selected_step != 1250:
        raise ValueError("The 25M recipe uses the D4 Agent selected at update 1250")
    student_step = int(torch.load(args.student, map_location="cpu", weights_only=True, mmap=True)["step"])
    files = [args.joint, args.student, args.rows, *(args.labels / x for x in replay.LABEL_FILES)]
    fingerprints = [{p.name: fingerprint(p) for p in files} if rank == 0 else None]
    if size > 1:
        dist.broadcast_object_list(fingerprints, src=0, device=device)
    cfg = dict(RECIPE, horizon=args.horizon, gamma=args.gamma, gae_lambda=args.gae_lambda,
               horizon_bootstrap=args.horizon_bootstrap,
               finite_window=not args.horizon_bootstrap,
               value_clock="episode decisions remaining / 300" if args.horizon_bootstrap else "window decisions remaining",
               mode=args.mode, world_size=size, per_rank=args.per_rank,
               global_rollout_starts=size * args.per_rank, budget=args.budget, eval_every=args.eval_every,
               snapshot_every=args.snapshot_every, development_starts=args.limit or 1024,
               profile_limit=args.limit, phase2_step=selected_step, student_step=student_step,
               phase2_sha256=fingerprints[0][args.joint.name], inputs=fingerprints[0])
    v_scale = replay.HORIZON if args.horizon_bootstrap else args.horizon
    heads, model, aopt, vopt = make_heads(bc, args, device, size, horizon=args.horizon, value_time_scale=v_scale)
    generators = rngs(device, args.seed, rank)
    step = iteration = 0
    past = 0.
    if args.resume is not None:
        step, iteration, past = restore(args.resume, cfg, heads, (aopt, vopt), generators, rank)
        if step >= args.budget:
            raise ValueError(f"The resume checkpoint is already at {step:,}; choose a larger cumulative budget")
        if rank == 0:
            trim_to_checkpoint(out, old_cfg, step, iteration)
    pools = replay.load(wm, device, rank, size, rows_path=args.rows, frames_path=args.frames,
                          labels_dir=args.labels, limit=args.limit)
    tr, va = pools[0], pools[1]
    if args.mode == "train" and (len(tr[0]) != 85469 or len(va[0]) != 1024):
        raise ValueError("The full archived training or development start population changed")
    baseline = panel(heads.scale_reference, wm, va, replay.VALID_SEED, rank, size, horizon=args.horizon)
    if rank == 0:
        config_file.write_text(json.dumps(cfg, indent=2) + "\n")
        np.savez_compressed(out / "validation_panel.npz", frames=va[2], episodes=va[3], bc=baseline)
        if step == 0:
            emit(out / "metrics.jsonl", dict(step=0, imagined_steps=0, wall_s=0., **panel_metrics(baseline, baseline, va[3])))
    torch.cuda.reset_peak_memory_stats(device)
    while step < args.budget:
        boundary = min(args.budget, (step // args.eval_every + 1) * args.eval_every)
        iteration += 1
        row = one_update(heads, model, (aopt, vopt), wm, tr, generators, boundary-step, iteration, args, rank, size, device)
        step += row["effective_steps"]
        if step > boundary:
            raise ValueError("Effective-step budget exceeded")
        if rank == 0:
            emit(out / "train.jsonl", dict(**row, step=iteration, imagined_steps=step,
                     wall_s=past + time.monotonic()-started, real_training_steps=0))
        if step == boundary:
            result = panel(heads.actor, wm, va, replay.VALID_SEED, rank, size, horizon=args.horizon)
            states = saved_rngs(generators, rank, size)
            if rank == 0:
                wall = past + time.monotonic()-started
                metrics = dict(step=iteration, imagined_steps=step, wall_s=wall, **panel_metrics(result, baseline, va[3]))
                emit(out / "metrics.jsonl", metrics)
                np.savez_compressed(out / f"validation_{step:07}.npz", policy=result)
                lean = dict(config=cfg, actor=heads.actor.state_dict(), imagined_steps=step, step=iteration, wall_s=wall)
                full = dict(**lean, value=heads.value_net.state_dict(), actor_opt=aopt.state_dict(),
                            value_opt=vopt.state_dict(), worker_rng=states, real_training_steps=0)
                save_recovery(out, full, lean, step % args.snapshot_every == 0 or step == args.budget)
                print(json.dumps(metrics), flush=True)
    if args.mode == "profile":
        if any(p.grad is not None for net in (*wm, heads.scale_reference) for p in net.parameters()):
            raise ValueError("A frozen model received gradients")
        peak = int(torch.cuda.max_memory_reserved(device)) // 2**20
        (out / "profile.json").write_text(json.dumps(dict(peak_reserved_mib=peak, final_steps=step,
            restored_streams=len(generators) if args.resume else 0, wall_s=time.monotonic()-started), indent=2) + "\n")


def input_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("mode", choices=("profile", "train"))
    parser.add_argument("--input", type=Path, default=Path("inputs"), help="Extracted input bundle root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Full checkpoint, including all collection RNG streams")
    for name in ("joint", "student", "fm", "selection", "rows", "frames", "labels"):
        parser.add_argument(f"--{name}", type=Path)
    return parser


def resolve_inputs(args):
    for name, rel in dict(joint="artifacts/checkpoints/selected_agent.pt", student="artifacts/checkpoints/dmd250.pt",
                          fm="artifacts/checkpoints/selected_fm.pt", selection="artifacts/checkpoints/selection.json", rows="data/rows.npz",
                          frames="data/frames.npy", labels="artifacts/labels").items():
        if getattr(args, name) is None:
            setattr(args, name, args.input / rel)


def optimizer_settings(args, recipe):
    for key, value in dict(seed="seed", epochs="epochs", minibatch="global_minibatch", clip="clip",
                           target_kl="target_old_to_new_kl", lr="actor_lr", value_lr="value_lr",
                           fixed_bc_scale="fixed_exploration_bc_scale", bc_kl="bc_kl").items():
        setattr(args, key, recipe[value])
    if getattr(args, "gamma", None) is None:
        args.gamma = recipe["gamma"]
    if getattr(args, "gae_lambda", None) is None:
        args.gae_lambda = recipe["gae_lambda"]
    if getattr(args, "horizon_bootstrap", None) is None:
        args.horizon_bootstrap = recipe["horizon_bootstrap"]


    if getattr(args, "horizon", None) is None:
        args.horizon = recipe["horizon"]


def main():
    parser = input_parser(__doc__)
    parser.add_argument("--horizon", type=int, default=RECIPE["horizon"], choices=(1, 2, 4, 8, 16, 32))
    parser.add_argument("--budget", type=int, help="Cumulative effective imagined transitions (train: 25M)")
    parser.add_argument("--per-rank", type=int, help="Starts per rank per rollout (default: round((5376 // horizon) / world_size))")
    parser.add_argument("--gamma", type=float, default=RECIPE["gamma"])
    parser.add_argument("--gae-lambda", type=float, default=RECIPE["gae_lambda"])
    parser.add_argument("--no-bootstrap", dest="horizon_bootstrap", action="store_false", default=True)
    args = parser.parse_args()
    resolve_inputs(args)
    size = int(os.environ.get("WORLD_SIZE", 1))
    if args.mode == "profile" and size < 1:
        parser.error("WORLD_SIZE must be >= 1")
    target_starts = max(size, 5376 // args.horizon)
    default_per_rank = max(1, round(target_starts / size)) if args.mode == "train" else 4
    per_rank = default_per_rank if args.per_rank is None else args.per_rank
    prof_step = per_rank * args.horizon * size
    args.limit, args.per_rank, args.eval_every, args.snapshot_every, budget = (
        (None, per_rank, 50_000, 1_000_000, 25_000_000) if args.mode == "train" else (64, per_rank, prof_step, prof_step, 2 * prof_step))
    args.budget = budget if args.budget is None else args.budget
    if args.budget <= 0 or args.budget % args.eval_every:
        parser.error(f"The budget must be a positive multiple of {args.eval_every:,} effective steps")
    optimizer_settings(args, RECIPE)
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    if size > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=8))
    try:
        run(args, int(os.environ.get("RANK", 0)), size, device)
    finally:
        if size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
