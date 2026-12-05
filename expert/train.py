"""Zero-demonstration online H-JEPA + SAC / MBPO (+ 4-step FDM aux) training and replay export CLI.

Example usage:
  python -m expert.train --recipe mbpo_wm4_aux --backbone dinov2 \
      --steps 270000 --out runs/expert_mbpo_wm4 --export-dir runs/expert_mbpo_wm4/export
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from expert.jepa import (
    CLSEncoder,
    Geometry,
    HISTORY,
    JEPABackbone,
    SIGREG_WEIGHT,
    build_vit_backbone,
    jepa_optimizer,
    sample_ssl_views,
)
from expert.replay import EncoderPublisher, OnlineReplay, export_episodes, running_peak_reward
from expert.rl import OnlineLearner
from standard_env import FIXED_SEED, FRESH_BASE, ONLINE_SEED, StandardEnv, TRAIN_SEED, WARM_SEED


@torch.no_grad()
def evaluate_panel(
    behavior_encoder: CLSEncoder,
    actor: nn.Module,
    seed_start: int,
    episodes: int,
    device: torch.device,
) -> dict:
    env = StandardEnv()
    was_training = behavior_encoder.training
    behavior_encoder.eval()
    peaks: list[float] = []
    wins95 = 0
    wins90 = 0
    try:
        for i in range(episodes):
            frame, info = env.reset(seed_start + i)
            peak = float(info["coverage"])
            for _ in range(300):
                img = torch.as_tensor(frame[None], device=device)
                img_pad = img.expand(32, -1, -1, -1)
                z = behavior_encoder(img_pad)[:1]
                act = actor.act(z, deterministic=True)[0].cpu().numpy()
                frame, _, term, trunc, step_info = env.step(act)
                peak = max(peak, float(step_info["coverage"]))
                if term or trunc:
                    break
            peaks.append(peak)
            wins95 += int(peak > 0.95)
            wins90 += int(peak > 0.90)
    finally:
        behavior_encoder.train(was_training)
        env.close()
    return {
        "episodes": episodes,
        "mean_peak_coverage": float(np.mean(peaks)),
        "wins_gt_95": wins95,
        "wins_gt_90": wins90,
    }


def run_training(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    vit, native_dim = build_vit_backbone(args.backbone, args.dinov2_weights)
    online_encoder = CLSEncoder(vit, native_dim=native_dim)
    jepa = JEPABackbone(online_encoder).to(device)
    ssl_opt = jepa_optimizer(jepa)
    behavior_encoder = copy.deepcopy(jepa.encoder).requires_grad_(False).eval()
    geometry = Geometry(device)

    replay = OnlineReplay(capacity=args.capacity, device=device)
    publisher = EncoderPublisher(replay, jepa.encoder, behavior_encoder)
    learner = OnlineLearner(
        recipe=args.recipe,
        ssl_action_embedder=jepa.action,
        fdm_aux_weight=args.fdm_aux_weight,
        device=device,
    )

    t0 = time.monotonic()
    # 1. Uniform random warm-up interaction (zero human demonstrations)
    env = StandardEnv()
    warm_seed = WARM_SEED
    try:
        while replay.total_steps < args.warmup_steps:
            frame, info = env.reset(warm_seed)
            prev_peak = float(info["coverage"])
            replay.start_episode(0, warm_seed, frame, prev_peak)
            for _ in range(300):
                act = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
                frame, _, term, trunc, step_info = env.step(act)
                cov = float(step_info["coverage"])
                rew, prev_peak, _ = running_peak_reward(cov, prev_peak)
                cut_now = (replay.total_steps + 1 == args.warmup_steps) and not (term or trunc)
                replay.add_step(0, act, frame, rew, cov, term, trunc or cut_now)
                if term or trunc or replay.total_steps >= args.warmup_steps:
                    break
            warm_seed += 1
    finally:
        env.close()

    # 2. Warm H-JEPA (FDM + IDM + 0.09 SIGReg) representation fit
    jepa.train()
    for ssl_step in range(1, args.warm_ssl_steps + 1):
        slot = (ssl_step - 1) % HISTORY
        x, a, adj = replay.sample_ssl_batch(args.ssl_batch, slot, rng)
        fdm, sigreg, idm = jepa.losses(x, a, adj, slot)
        ssl_opt.zero_grad(set_to_none=True)
        (fdm + args.idm_weight * idm + args.sigreg_weight * sigreg).backward()
        nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
        ssl_opt.step()

    publisher.publish_all(step=replay.total_steps, reason="warm_fit")

    # 3. Warm 1-step / 4-step world-model prefit & shrinkage calibration for MBPO recipes
    if learner.world is not None:
        all_rows = np.arange(replay.size)
        split = max(1, int(0.8 * len(all_rows)))
        train_rows, held_rows = all_rows[:split], all_rows[split:]
        for _ in range(args.warm_wm_steps):
            chosen = rng.choice(train_rows, size=min(args.batch_size, len(train_rows)), replace=True)
            one_b = replay.transition_batch(chosen)
            four_b = replay.sample_four_step_batch(args.batch_size, rng) if args.recipe == "mbpo_wm4_aux" else None
            learner.fit_world_step(one_b, four_b)
        with torch.no_grad():
            learner.world.calibration.copy_(learner.world.moments(replay.transition_batch(held_rows)))

    # 4. Online RL + periodic H-JEPA updates + drift-controlled CLS publication
    envs = [StandardEnv() for _ in range(args.lanes)]
    lane_frames: list[np.ndarray] = []
    lane_peaks: list[float] = []
    next_online_seed = ONLINE_SEED
    eval_history: list[dict] = []
    prev_fixed_wins = 0

    try:
        for lane, e in enumerate(envs):
            f, info = e.reset(next_online_seed)
            cov = float(info["coverage"])
            replay.start_episode(lane, next_online_seed, f, cov)
            lane_frames.append(f)
            lane_peaks.append(cov)
            next_online_seed += 1

        ssl_updates = 0
        while replay.total_steps < args.steps:
            # Batch-encode all active lanes through the frozen published encoder
            imgs = torch.as_tensor(np.stack(lane_frames, axis=0), device=device)
            if len(imgs) < 32:
                imgs = torch.cat((imgs, imgs[-1:].expand(32 - len(imgs), -1, -1, -1)), dim=0)
            with torch.no_grad():
                z_lanes = behavior_encoder(imgs)[: len(envs)]
                actions = learner.pi.act(z_lanes, deterministic=False).cpu().numpy()

            new_rows: list[int] = []
            for lane, e in enumerate(envs):
                if replay.total_steps >= args.steps:
                    break
                f, _, term, trunc, step_info = e.step(actions[lane])
                cov = float(step_info["coverage"])
                rew, lane_peaks[lane], _ = running_peak_reward(cov, lane_peaks[lane])
                with torch.no_grad():
                    f_t = torch.as_tensor(f[None], device=device).expand(32, -1, -1, -1)
                    nxt_z = behavior_encoder(f_t)[0]
                row = replay.add_step(lane, actions[lane], f, rew, cov, term, trunc, next_embedding=nxt_z)
                new_rows.append(row)
                lane_frames[lane] = f
                if term or trunc:
                    f_reset, r_info = e.reset(next_online_seed)
                    r_cov = float(r_info["coverage"])
                    with torch.no_grad():
                        fr_t = torch.as_tensor(f_reset[None], device=device).expand(32, -1, -1, -1)
                        rz = behavior_encoder(fr_t)[0]
                    replay.start_episode(lane, next_online_seed, f_reset, r_cov, embedding=rz)
                    lane_frames[lane] = f_reset
                    lane_peaks[lane] = r_cov
                    next_online_seed += 1

            if new_rows:
                learner.observe_real_transitions(replay.transition_batch(np.asarray(new_rows)))

            # Off-policy updates: UTD critic updates + 1 actor update per newly collected step
            steps_before = replay.total_steps - len(new_rows)
            for offset in range(1, len(new_rows) + 1):
                step_now = steps_before + offset
                for _ in range(args.utd):
                    real_b = replay.sample_transitions(args.batch_size, rng)
                    four_b = (
                        replay.sample_four_step_batch(args.batch_size, rng)
                        if args.recipe == "mbpo_wm4_aux"
                        else None
                    )
                    learner.critic_step(real_b, four_b)
                act_b = replay.sample_transitions(args.batch_size, rng)[:, : learner.state_dim]
                learner.actor_step(act_b)

                # Online H-JEPA update every `ssl_period` physical steps
                online_steps = step_now - args.warmup_steps
                if online_steps > 0 and online_steps % args.ssl_period == 0:
                    slot = (args.warm_ssl_steps + ssl_updates) % HISTORY
                    x, a, adj = replay.sample_ssl_batch(args.ssl_batch, slot, rng)
                    groups_np, shifts_np = sample_ssl_views(len(x), ssl_updates, seed=args.seed)
                    groups = torch.as_tensor(groups_np, device=device)
                    shifts = torch.as_tensor(shifts_np, device=device)
                    pair_rgb = torch.cat((x, adj[:, None]), dim=1)
                    pair_rgb = geometry.images(pair_rgb, groups, shifts)
                    a = geometry.relative_actions(a, groups)
                    jepa.train()
                    fdm, sigreg, idm = jepa.losses(pair_rgb[:, :4], a, pair_rgb[:, 4], slot)
                    ssl_opt.zero_grad(set_to_none=True)
                    (fdm + args.idm_weight * idm + args.sigreg_weight * sigreg).backward()
                    nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
                    ssl_opt.step()
                    ssl_updates += 1

                # Periodic encoder publication check & fixed-panel evaluation
                if online_steps > 0 and online_steps % args.eval_every == 0:
                    pub_event = publisher.consider(step_now, interval=args.eval_every)
                    fixed_eval = evaluate_panel(behavior_encoder, learner.pi, FIXED_SEED, args.eval_episodes, device)
                    record = {
                        "step": step_now,
                        "wall_seconds": time.monotonic() - t0,
                        "publication": pub_event["mode"],
                        "fixed": fixed_eval,
                    }
                    gate_wins = int(np.ceil(0.70 * args.eval_episodes))
                    if prev_fixed_wins >= gate_wins and fixed_eval["wins_gt_95"] >= gate_wins:
                        indep = evaluate_panel(
                            behavior_encoder,
                            learner.pi,
                            FRESH_BASE + step_now,
                            args.eval_episodes,
                            device,
                        )
                        record["independent"] = indep
                        if indep["wins_gt_95"] >= gate_wins and args.stop_on_gate:
                            eval_history.append(record)
                            return _finalize(args, out_dir, jepa, behavior_encoder, learner, replay, eval_history)
                    prev_fixed_wins = fixed_eval["wins_gt_95"]
                    eval_history.append(record)
    finally:
        for e in envs:
            e.close()

    return _finalize(args, out_dir, jepa, behavior_encoder, learner, replay, eval_history)


def _finalize(args, out_dir: Path, jepa, behavior_encoder, learner, replay: OnlineReplay, eval_history: list[dict]) -> dict:
    ckpt_path = out_dir / "checkpoint.pt"
    torch.save(
        {
            "recipe": args.recipe,
            "backbone": args.backbone,
            "steps": replay.total_steps,
            "jepa": jepa.state_dict(),
            "published_encoder": behavior_encoder.state_dict(),
            "learner": learner.state_dict(),
        },
        ckpt_path,
    )
    summary = {
        "recipe": args.recipe,
        "backbone": args.backbone,
        "total_steps": replay.total_steps,
        "completed_episodes": len(replay.completed_episodes),
        "evaluations": eval_history,
        "checkpoint": str(ckpt_path),
    }
    if args.export_dir:
        export_json = export_episodes(replay.all_exportable_episodes(), args.export_dir)
        summary["export_manifest"] = str(export_json)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", choices=OnlineLearner.RECIPES, default="mbpo_wm4_aux")
    p.add_argument("--backbone", choices=("dinov2", "scratch"), default="dinov2")
    p.add_argument("--dinov2-weights", type=str, default=None, help="Optional local path to dinov2_vits14.pth")
    p.add_argument("--steps", type=int, default=270_000)
    p.add_argument("--warmup-steps", type=int, default=5_000)
    p.add_argument("--warm-ssl-steps", type=int, default=1_800)
    p.add_argument("--warm-wm-steps", type=int, default=1_024)
    p.add_argument("--ssl-period", type=int, default=64)
    p.add_argument("--ssl-batch", type=int, default=32)
    p.add_argument("--sigreg-weight", type=float, default=SIGREG_WEIGHT)
    p.add_argument("--idm-weight", type=float, default=1.0)
    p.add_argument("--fdm-aux-weight", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--utd", type=int, default=4)
    p.add_argument("--lanes", type=int, default=12)
    p.add_argument("--capacity", type=int, default=150_000)
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--stop-on-gate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=TRAIN_SEED)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--export-dir", type=str, default=None)
    return p


def main() -> None:
    args = build_parser().parse_args()
    summary = run_training(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
