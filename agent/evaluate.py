"""Evaluate BC, PPO, and CQL on seed-paired official PushT resets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np

import standard_env
from standard_env import ACTION_PROTOCOL, ENV_ID, HORIZON
from .policy import fingerprint


LANES = 8
BOOTSTRAP_SEED = 26090302
BOOTSTRAP_DRAWS = 20_000
METRICS = ("win", "official_return", "peak_coverage", "final_coverage", "steps",
           "true_peak_gain", "coverage_mae", "coverage_bias", "coverage_max_abs_error",
           "max_predicted_coverage", "predicted_peak_gain")
PANELS = {"fixed": (41_000_000, 50), "independent": (42_600_000, 250)}
PROTOCOL = dict(
    env=ENV_ID, gym_pusht_version="0.1.8", action_protocol=ACTION_PROTOCOL, horizon=HORIZON, lanes=LANES,
    observation="current rendered RGB, frozen Wan2.1 first-frame codec and Agent CLS",
    action_readout="deterministic tanh(mu)", reward="sum of official per-step rewards",
    win="first physical post-step coverage > 0.95", peak="maximum post-step true coverage",
)


def make_policy(encode, actor, with_peak):
    import torch

    history = {}

    def policy(images, seeds, ticks):
        states, predicted = encode(images)
        if with_peak:
            for seed, tick, value in zip(seeds, ticks, predicted.unbind(), strict=True):
                history[seed] = value if tick == 0 else torch.maximum(value, history[seed])
            states = torch.cat((states, torch.stack([history[seed] for seed in seeds])[:, None]), dim=-1)
        mu, _ = actor(states)
        output = torch.cat((mu.tanh(), predicted[:, None]), dim=-1).cpu().numpy()
        return output[:, :2], output[:, 2]

    return policy


def live_group(policy, encode_final, env, first, count):
    rows, worlds, frames, final_frames, coverages = {}, {}, {}, {}, {}
    try:
        for seed in range(first, first + count):
            world = worlds[seed] = env.StandardEnv()
            frames[seed], info = world.reset(seed)
            reset = float(info["coverage"])
            if not 0 <= reset <= 1:
                raise ValueError(f"Invalid reset coverage on seed {seed}: {reset}")
            rows[seed] = dict(seed=seed, initial_coverage=reset, steps=0, official_return=0., peak_coverage=0.,
                              initial_rgb_sha256=sha256(frames[seed].tobytes()).hexdigest())
            coverages[seed] = dict(true=[reset], predicted=[], relative_actions=[])
        active = list(worlds)
        while active:
            batch = np.stack([frames[seed] for seed in active])
            actions, estimates = policy(batch, active, [rows[seed]["steps"] for seed in active])
            still_active = []
            for seed, action, estimated in zip(active, actions, estimates, strict=True):
                trace = coverages[seed]
                trace["relative_actions"].append(np.asarray(action, dtype=np.float32).copy())
                frames[seed], reward, terminated, truncated, info = worlds[seed].step(action)
                coverage = float(info["coverage"])
                row = rows[seed]
                row["steps"] += 1
                step = row["steps"]
                if (
                    not 0 <= coverage <= 1
                    or terminated != (coverage > .95)
                    or info["is_success"] != terminated
                    or truncated != (step == HORIZON)
                    or reward != min(1., max(0., coverage / .95))
                ):
                    raise ValueError(f"Official step/reward/termination mismatch on seed {seed}, step {step}")
                trace["predicted"].append(float(estimated))
                trace["true"].append(coverage)
                row["official_return"] += reward
                row["peak_coverage"] = max(coverage, row["peak_coverage"])
                if terminated or truncated:
                    final_frames[seed] = frames[seed]
                    row.update(win=terminated, truncated=truncated, final_coverage=coverage,
                               first95_step=step if terminated else None,
                               true_peak_gain=max(row["peak_coverage"] - row["initial_coverage"], 0.))
                else:
                    still_active.append(seed)
            active = still_active
    finally:
        for world in worlds.values():
            world.close()

    seeds = list(rows)
    final_estimates = encode_final(np.stack([final_frames[seed] for seed in seeds]))
    for seed, estimate in zip(seeds, final_estimates, strict=True):
        values = coverages[seed]
        values["predicted"].append(float(estimate))
        actual = np.asarray(values["true"])
        predicted = np.asarray(values["predicted"])
        if actual.shape != predicted.shape or np.any(~np.isfinite(predicted) | (predicted < 0) | (predicted > 1)):
            raise ValueError(f"Invalid or misaligned coverage predictions on seed {seed}")
        error = predicted - actual
        worst = int(np.abs(error).argmax())
        rows[seed].update(coverage_frames=len(error), coverage_mae=float(np.abs(error).mean()),
                          coverage_bias=float(error.mean()), coverage_max_abs_error=float(abs(error[worst])),
                          worst_coverage_error=dict(frame=worst, predicted=predicted[worst], true=actual[worst]),
                          reset_predicted_coverage=float(predicted[0]), final_predicted_coverage=float(predicted[-1]),
                          max_predicted_coverage=float(predicted.max()),
                          predicted_peak_gain=float(predicted.max() - predicted[0]),
                          false_positive95_frames=int(((predicted[1:] > .95) & (actual[1:] <= .95)).sum()),
                          false_negative95_frames=int(((predicted[1:] <= .95) & (actual[1:] > .95)).sum()))
    return list(rows.values()), coverages


def load_models(source, device):
    import torch
    from torch import nn

    from .model import AgentTeacher
    from .policy import ContinuousActor, frozen, load_policy

    phase2 = torch.load(source["phase2"], map_location="cpu", mmap=True, weights_only=True)
    if phase2["step"] != source["phase2_step"]:
        raise ValueError("Frozen visual checkpoint update changed")
    teacher = frozen(AgentTeacher(), phase2["teacher"], device)
    coverage = frozen(nn.Linear(512, 1), phase2["coverage"], device)
    if source["policy"] == "bc":
        actor = frozen(ContinuousActor(), phase2["actor"], device)
    else:
        actor = load_policy(source["checkpoint"], device)
    return teacher, coverage, actor


def worker(source, gpu, groups):
    import torch
    from .policy import agent_context
    from data.codec import FrameCodec

    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    start = perf_counter()
    if (standard_env.ENV_ID, standard_env.ACTION_PROTOCOL, standard_env.HORIZON) != (ENV_ID, ACTION_PROTOCOL, HORIZON):
        raise ValueError("Real environment configuration changed")
    teacher, coverage, actor = load_models(source, device)
    codec = FrameCodec(device=device, weight=source["vae"])

    def encode(images):
        _, states = agent_context(teacher, codec.encode_rgb(images).float())
        return states, coverage(states).squeeze(-1).float().sigmoid()

    def encode_final(images):
        return encode(images)[1].cpu().numpy()

    ready = perf_counter() - start
    print(f'{source["policy"]} gpu={gpu} ready in {ready:.1f}s; groups={groups}', flush=True)
    rows, coverages, timings = {}, {}, []
    with torch.inference_mode():
        for name, first, count in groups:
            began = perf_counter()
            policy = make_policy(encode, actor, source["policy"] != "bc")
            group, traces = live_group(policy, encode_final, standard_env, first, count)
            rows.setdefault(name, []).extend(group)
            coverages.setdefault(name, {}).update(traces)
            seconds = perf_counter() - began
            steps = sum(row["steps"] for row in group)
            timings.append(dict(panel=name, first=first, episodes=count, steps=steps, seconds=seconds))
            print(f'{source["policy"]} gpu={gpu} {name} {first}..{first+count-1}: '
                  f'{sum(row["win"] for row in group)}/{count}, {steps} steps in {seconds:.1f}s', flush=True)
    return rows, coverages, dict(gpu=gpu, initialization_seconds=ready, groups=timings,
                                 peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                                 peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)


def bootstrap(values, seed):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return []
    draws = np.random.default_rng(seed).integers(len(values), size=(BOOTSTRAP_DRAWS, len(values)))
    # Resample whole episodes (or whole same-reset differences).
    intervals = []
    for column in values.T:
        samples = column[draws].mean(axis=1)
        intervals.append(dict(mean=float(column.mean()), ci95=np.percentile(samples, (2.5, 97.5)).tolist()))
    return intervals


def atomic_json(path, report):
    pending = path.with_suffix(".pending")
    with pending.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    pending.replace(path)


def summarize(rows, coverage, seed):
    wins = [row for row in rows if row["win"]]
    error = np.concatenate([np.subtract(v["predicted"], v["true"]) for v in coverage.values()])
    overall = bootstrap([[row[key] for key in METRICS] for row in rows], seed)
    return dict(episodes=len(rows), wins=len(wins), win_rate=len(wins) / len(rows),
                env_steps=sum(row["steps"] for row in rows),
                mean_first95_step=float(np.mean([row["first95_step"] for row in wins])) if wins else None,
                overall=dict(zip(METRICS, overall, strict=True)), per_episode=rows,
                coverage_error=dict(frames=len(error), mae=float(np.abs(error).mean()),
                    p95_abs=float(np.percentile(np.abs(error), 95)), max_abs=float(np.abs(error).max()),
                    bias=float(error.mean()), false_positive95_frames=sum(r["false_positive95_frames"] for r in rows),
                    false_negative95_frames=sum(r["false_negative95_frames"] for r in rows)))


def paired_reset_error(left, right):
    if len(left) != len(right) or not left:
        raise ValueError("Paired policies require the same nonempty reset panel")
    errors = []
    for a, b in zip(left, right, strict=True):
        if (a["seed"], a["initial_rgb_sha256"]) != (b["seed"], b["initial_rgb_sha256"]):
            raise ValueError("Paired policies require identical seeds and exact reset RGB")
        errors.append(abs(a["initial_coverage"] - b["initial_coverage"]))
    if max(errors) > 1e-12:
        raise ValueError("Paired policies require identical reset geometry")
    return max(errors)


def write_traces(target, rows, coverage):
    seeds = np.asarray([row["seed"] for row in rows], dtype=np.int64)
    offsets = np.asarray([0, *np.cumsum([row["coverage_frames"] for row in rows])], dtype=np.int64)
    true = np.concatenate([coverage[seed]["true"] for seed in seeds])
    predicted = np.concatenate([coverage[seed]["predicted"] for seed in seeds]).astype(np.float32)
    actions = np.full((len(true),2),np.nan,dtype=np.float32)
    for i,seed in enumerate(seeds):
        values=np.asarray(coverage[seed]["relative_actions"],dtype=np.float32)
        start,end=offsets[i:i+2]
        if values.shape!=(end-start-1,2) or not np.isfinite(values).all():
            raise ValueError(f"Action sequence disagrees with episode length for seed {seed}")
        actions[start:end-1]=values
    path = target.with_suffix(".npz")
    with path.open("xb") as stream:
        np.savez_compressed(stream, seed=seeds, offsets=offsets, true=true, predicted=predicted,
                            relative_actions=actions)
    return path


def panel_groups(name, first, count):
    if name == "independent" and count > 100:
        # The reference 250 expands the first 100 without changing the group of four at its end.
        spans = ((first, first + 100), (first + 100, first + count))
    else:
        spans = ((first, first + count),)
    return [(name, start, min(LANES, end - start)) for begin, end in spans
            for start in range(begin, end, LANES)]


def checkpoint_source(args):
    import torch

    teacher_hash = fingerprint(args.joint)
    teacher = torch.load(args.joint, map_location="cpu", weights_only=True, mmap=True)
    if teacher["step"] != 1250:
        raise ValueError("Real D4 policy evaluation requires the selected Agent teacher at update 1250")
    state = teacher if args.policy == "bc" else torch.load(args.checkpoint, map_location="cpu",
                                                           weights_only=True, mmap=True)
    if args.policy != "bc":
        expected = state["config"]["phase2_sha256"]
        if expected != teacher_hash:
            raise ValueError("The selected actor needs a different frozen Agent teacher")
    return dict(policy=args.policy, phase2=str(args.joint), phase2_sha256=teacher_hash,
                phase2_step=teacher["step"], checkpoint=str(args.checkpoint),
                checkpoint_sha256=teacher_hash if args.policy == "bc" else fingerprint(args.checkpoint),
                checkpoint_update=state.get("step"), imagined_steps=state.get("imagined_steps"),
                archive_draws=state.get("archive_draws", state.get("samples")), vae=str(args.vae),
                vae_sha256=fingerprint(args.vae))


def evaluate(args):
    source = checkpoint_source(args)
    args.out.mkdir(parents=True, exist_ok=True)
    panels = args.panel or ["fixed", "independent"]
    if len(panels) != len(set(panels)):
        raise ValueError("Each panel may be specified once")
    groups, targets = [], {}
    for name in panels:
        first, count = PANELS[name]
        count = count if args.limit is None else min(count, args.limit)
        target = args.out / f"{name}.json"
        if target.exists() or target.with_suffix(".npz").exists():
            raise FileExistsError(target)
        targets[name] = target, first, count
        groups.extend(panel_groups(name, first, count))
    gpus = args.gpus[:len(groups)]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=len(gpus), mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(worker, source, gpu, groups[index::len(gpus)]) for index, gpu in enumerate(gpus)]
        shards = [job.result() for job in jobs]
    elapsed = perf_counter() - started
    for name, (target, first, count) in targets.items():
        rows = sorted((row for episodes, _, _ in shards for row in episodes.get(name, [])), key=lambda r: r["seed"])
        if [r["seed"] for r in rows] != list(range(first, first + count)):
            raise ValueError("Missing or unordered official episodes")
        traces = {seed: trace for _, panels, _ in shards for seed, trace in panels.get(name, {}).items()}
        result = summarize(rows, traces, BOOTSTRAP_SEED + int(name == "independent"))
        trace_path = write_traces(target, rows, traces)
        report = dict(**source, panel=name, protocol=PROTOCOL, seed_start=first, episodes=count,
                      trace_file=trace_path.name, wall_seconds=elapsed, workers=[s[2] for s in shards], result=result)
        try:
            atomic_json(target, report)
        except Exception:
            trace_path.unlink()
            raise
        print(json.dumps(dict(path=str(target), policy=args.policy, wins=result["wins"], episodes=count,
                              mean_peak=result["overall"]["peak_coverage"]["mean"])), flush=True)


def compare(candidate, reference, out):
    left = json.loads(candidate.read_text())
    right = json.loads(reference.read_text())
    for key in ("protocol", "panel", "phase2_sha256", "vae_sha256"):
        if left[key] != right[key]:
            raise ValueError(f"Cannot pair reports with different {key}")
    observed, baseline = left["result"]["per_episode"], right["result"]["per_episode"]
    reset_error = paired_reset_error(observed, baseline)
    pairs = list(zip(observed, baseline, strict=True))
    values = [[float(a[k]) - float(b[k]) for k in METRICS] for a, b in pairs]
    delta = bootstrap(values, BOOTSTRAP_SEED + int(left["panel"] == "independent"))
    wins = {f"{a}{b}": sum(int(x["win"]) == a and int(y["win"]) == b for x, y in pairs)
            for a in (0, 1) for b in (0, 1)}
    result = dict(panel=left["panel"], pairs=len(pairs), candidate=str(candidate), reference=str(reference),
                  bootstrap_draws=BOOTSTRAP_DRAWS, max_reset_coverage_abs_roundoff=reset_error,
                  wins=dict(candidate=left["result"]["wins"], reference=right["result"]["wins"], pairs=wins),
                  candidate_minus_reference=dict(zip(METRICS, delta, strict=True)))
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    eval_parser = commands.add_parser("evaluate", help="Run one deterministic actor on official resets")
    eval_parser.add_argument("--policy", choices=("bc", "ppo", "cql"), required=True)
    eval_parser.add_argument("--checkpoint", type=Path, help="Actor checkpoint for PPO or CQL")
    eval_parser.add_argument("--input", type=Path, default=Path("inputs"), help="Extracted input bundle root")
    eval_parser.add_argument("--joint", type=Path, help="Selected D4 Agent teacher with BC, Agent CLS and coverage heads")
    eval_parser.add_argument("--vae", type=Path, help="Wan2.1 VAE checkpoint")
    eval_parser.add_argument("--out", type=Path, required=True)
    eval_parser.add_argument("--panel", choices=PANELS, action="append", help="Repeat to choose multiple panels")
    eval_parser.add_argument("--gpus", type=int, nargs="+", default=[0], help="CUDA-visible device indices")
    eval_parser.add_argument("--limit", type=int, help="Only evaluate the first N seeds for a smoke check")
    cmp_parser = commands.add_parser("compare", help="Compare existing reports by paired reset seed")
    cmp_parser.add_argument("candidate", type=Path)
    cmp_parser.add_argument("reference", type=Path)
    cmp_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args.candidate, args.reference, args.out)
        return
    args.joint = args.joint or args.input / "artifacts/checkpoints/selected_agent.pt"
    args.vae = args.vae or args.input / "wan/Wan2.1_VAE.pth"
    if args.policy == "bc":
        if args.checkpoint is not None:
            parser.error("Select the BC checkpoint with --joint")
        args.checkpoint = args.joint
    elif args.checkpoint is None:
        parser.error("PPO and CQL require --checkpoint")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if min(args.gpus) < 0 or len(args.gpus) != len(set(args.gpus)):
        parser.error("--gpus requires unique, nonnegative indices")
    evaluate(args)


if __name__ == "__main__":
    main()
