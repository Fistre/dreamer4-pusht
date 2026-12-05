"""Train the jointly supervised Agent CLS used by the imagination policy."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from world.data import Replay
from world.paths import AUX, CHECKPOINTS, DATA, FM, PEAK_RANKS, PHYSICS, RGB_PANEL, VIEWS
from world.train import frozen, load

from .model import AgentTeacher
from .supervision import Dataset, Joint
from .validation import Panel, ValidationPixels, categorical

WIDTH = 512
SEED = 4271
WARMUP = 500
HORIZON = 20000
VAL_EVERY = 250
BC_SEED = 125011
BC_BATCH = 256
LOG_STD_MIN, LOG_STD_MAX = -5., 2.


def record(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(row, allow_nan=False), flush=True)


def save(path, state):
    tmp = path.with_suffix(".pending")
    torch.save(state, tmp)
    tmp.replace(path)


def optimizer_for(model):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        new = not name.startswith("teacher.") or name.startswith("teacher.agent_")
        decay = .01
        if p.ndim <= 1 or "norm" in name:
            decay = 0.
        elif not new and any(k in name for k in (".qkv.", ".out.", ".ff.")):
            decay = .1
        groups.setdefault((3. if new else .3, decay), []).append(p)
    return torch.optim.AdamW([dict(params=params, multiplier=m, weight_decay=d)
                              for (m, d), params in groups.items()], lr=1e-4, fused=True)


def learning_rate(step):
    if step < WARMUP:
        factor = step / WARMUP
    else:
        factor = .5 * (1 + math.cos(math.pi * (step - WARMUP) / (HORIZON - WARMUP)))
    return max(1e-6, 1e-4 * factor)


def fit_linear(features, target, kind, device, max_iter=80):
    """Optimize a fixed train-only objective with the old head's coverage loss."""
    exact, censored = kind == 1, kind == 2
    if (features.shape != (len(kind), WIDTH) or not np.isfinite(features).all()
            or target.shape != kind.shape or not exact.any() or not (exact | censored).all()
            or not np.isfinite(target[exact]).all() or ((target[exact] < 0) | (target[exact] > 1)).any()):
        raise ValueError("Expected finite CLS features and observed train coverage labels")
    near = exact & (target >= .90)
    weight = np.full(len(kind), 1 / len(kind), dtype=np.float32)
    if near.any() and censored.any():
        # Match the old auxiliary head's mixture of uniform and rare draws.
        weight *= .75
        weight[near] += .125 / near.sum()
        weight[censored] += .125 / censored.sum()
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    ref = torch.as_tensor(np.where(exact, target, .95), dtype=torch.float32, device=device)
    exact = torch.as_tensor(exact, device=device)
    weight = torch.as_tensor(weight, device=device)
    success = torch.as_tensor(censored | (target > .95), dtype=torch.float32, device=device)
    linear = nn.Linear(WIDTH, 1, device=device)
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)
    optimizer = torch.optim.LBFGS(linear.parameters(), max_iter=max_iter, line_search_fn="strong_wolfe")

    def objective():
        pred = linear(x).flatten().sigmoid()
        residual = ref - pred
        residual = torch.where(exact, residual, F.relu(residual))
        crossing = F.binary_cross_entropy_with_logits((pred - .95) / .01, success, reduction="none")
        return (weight * (residual.square() + .005 * crossing)).sum()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        return loss

    initial = float(optimizer.step(closure).detach())
    final = float(objective().detach())
    if not np.isfinite((initial, final)).all() or final > initial:
        raise FloatingPointError(f"Coverage probe loss failed to improve: {initial}, {final}")
    record = dict(frames=len(kind), exact=int(exact.sum()), right_censored=int(censored.sum()),
                  high_exact=int(near.sum()), initial_loss=initial, final_loss=final,
                  iterations=optimizer.state[linear.weight]["n_iter"], max_iter=max_iter,
                  rare_mixture=float(.125 if near.any() and censored.any() else 0))
    return linear.eval().requires_grad_(False), record


@torch.inference_mode()
def features(teacher, replay, ids, device, batch):
    result = torch.empty((len(ids), WIDTH), dtype=torch.float32)
    for i in range(0, len(ids), batch):
        z = replay.images(ids[i:i + batch], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = teacher.agent_state(z).float()
        result[i:i + len(h)].copy_(h)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite Agent CLS features")
    return result


def likelihood(actor, states, inverse, log_jacobian):
    mu, raw = actor(states)
    log_std = raw.clamp(LOG_STD_MIN, LOG_STD_MAX)
    return .5 * ((inverse - mu) * (-log_std).exp()).square() + log_std + .5 * math.log(2 * math.pi) + log_jacobian


def fit_bc(args, teacher, replay, info):
    with np.load(args.data / "rows.npz", allow_pickle=False) as source:
        demo = source["bc"]
    train_ids = replay.single[0][demo[replay.single[0]]]
    val_ids = replay.single[1][demo[replay.single[1]]]
    ids = np.r_[train_ids, val_ids]
    train_count = len(train_ids)
    actions = replay.actions[ids]
    if not len(train_ids) or not len(val_ids) or (np.abs(actions) >= 1).any():
        raise ValueError("BC requires train/validation demonstrations with actions in (-1,1)")
    states = features(teacher, replay, replay.obs[ids], args.device, args.feature_batch).to(args.device)
    actions64 = torch.as_tensor(actions, device=args.device).double()
    inverse = actions64.atanh().float()
    log_jacobian = torch.log1p(-actions64.square()).float()
    torch.manual_seed(BC_SEED)
    from .policy import ContinuousActor
    actor = ContinuousActor(input_width=256)
    # Preserve the reference initialization order before fitting the 512-wide CLS input.
    actor.trunk[0] = nn.Linear(512, 256)
    actor.to(args.device)
    with torch.no_grad():
        actor.out.weight[2:].zero_()
        actor.out.bias[2:].zero_()
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-4, fused=args.device.type == "cuda")
    best, update = math.inf, 0
    for epoch in range(1, args.epochs + 1):
        actor.train()
        rng = torch.Generator(device=args.device).manual_seed(BC_SEED + epoch)
        for ids in torch.randperm(train_count, device=args.device, generator=rng).split(BC_BATCH):
            opt.zero_grad(set_to_none=True)
            loss = likelihood(actor, states[ids], inverse[ids], log_jacobian[ids]).mean()
            torch._assert_async(torch.isfinite(loss), "Nonfinite BC NLL")
            loss.backward()
            opt.step()
            update += 1
        actor.eval()
        with torch.inference_mode():
            parts = zip(states[train_count:].split(BC_BATCH), inverse[train_count:].split(BC_BATCH),
                        log_jacobian[train_count:].split(BC_BATCH), strict=True)
            nll = torch.cat([likelihood(actor, *batch) for batch in parts]).double().mean().item()
        record(args.out / "epochs.jsonl", dict(epoch=epoch, update=update, validation_nll=nll))
        state = dict(actor=actor.state_dict(), epoch=epoch, update=update, validation_nll=nll,
                     phase2=info["path"], phase2_step=info["step"], real_training_env_steps=0)
        if nll < best:
            best = nll
            save(args.out / "bc.pt", state)
    save(args.out / "final.pt", state)


def fit_initializers(args):
    args.device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename in ("bc.pt", "coverage_probe.pt"):
        if (args.out / filename).exists():
            raise FileExistsError(args.out / filename)
    ck = load(args.source)
    info = dict(path=str(args.source.resolve()), step=ck["step"])
    teacher = AgentTeacher()
    teacher.load_state_dict(ck["teacher"])
    teacher = frozen(teacher).to(args.device)
    del ck
    replay = Replay(args.data)

    torch.set_float32_matmul_precision("highest")
    ids = replay.labeled[0]
    states = features(teacher, replay, ids, args.device, 64).numpy()
    linear, fit = fit_linear(states, replay.coverage[ids], replay.coverage_kind[ids], args.device)
    del states
    save(args.out / "coverage_probe.pt", dict(weight=linear.weight.detach().cpu(), bias=linear.bias.detach().cpu(),
                link="sigmoid", split=0, teacher=info))
    record(args.out / "coverage_probe.jsonl", fit)
    torch.set_float32_matmul_precision("high")
    fit_bc(args, teacher, replay, info)


def selection_key(stage, validation):
    nll = validation["action_nll"]
    if stage == "warmup":
        return (nll,)
    error = validation["coverage_max_pp"]
    if stage == "balance":
        return (0, nll, error) if error <= 2 else (1, error, nll)
    return (error, nll)


def stopping_reason(stage, history, step, limit):
    if stage == "warmup":
        scores = [row["best_nll"] for row in history if row["step"] >= WARMUP]
        if len(scores) >= 5 and scores[-1] >= .995 * scores[-5]:
            return "four_validation_plateau"
    else:
        if stage == "balance" and history[-1]["coverage_max_pp"] <= 2:
            return "coverage_within_2pp"
        if step >= limit:
            return "update_budget"
        best, stale = math.inf, 0
        for row in history:
            error = row["coverage_max_pp"]
            if error < best:
                best, stale = error, 0
            elif row["step"] >= 1000:
                stale += 1
        if stale >= 2:
            return "two_validations_without_lower_worst_error"
    if step >= limit:
        return "update_budget"
    return None


def train(args):
    rank, size, local = (int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1)),
                         int(os.getenv("LOCAL_RANK", 0)))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    stage = args.stage
    continuous = stage != "warmup"
    augmented = stage == "augment"
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "latest.pt"
    if latest.exists() and args.resume is None:
        raise FileExistsError(latest)

    codec = None
    if rank == 0 and args.rgb_panel is not None:
        from data.codec import FrameCodec
        # Instantiate before opening the training process group.
        codec = FrameCodec(device=device, weight=args.vae)
    if stage == "warmup":
        torch.manual_seed(SEED)
    if size > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    if continuous:
        torch.manual_seed(SEED)

    setup = {}
    if not args.resume and stage == "warmup":
        setup["fm"] = args.source
    elif not args.resume and stage == "balance":
        setup.update(warmup=args.source, actor=args.actor, probe=args.probe)
    model = Joint(args.aux, continuous, **setup).to(device)
    data = Dataset(device, args.data, args.peak_ranks, continuous, args.cache if augmented else None)
    panel = Panel(1, args.data, args.physics) if continuous else None
    pixels = ValidationPixels(data, codec, args.rgb_panel) if codec else None
    runner = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False,
                                     gradient_as_bucket_view=True) if size > 1 else model
    optimizer = optimizer_for(model)
    torch.cuda.manual_seed(SEED + 2719 * (rank + 1))

    rows = data.data.single[0]
    global_batch = 432 if augmented else size * args.batch
    updates_per_epoch = math.ceil(len(rows) / global_batch)
    limit = (8 if continuous else 3) if args.profile else (args.updates or (2000 if continuous else HORIZON))
    inputs = dict(stage=stage, batch=global_batch, ranks=size, seed=SEED, data=str(args.data.resolve()),
                  aux=str(args.aux.resolve()), peak_ranks=str(args.peak_ranks.resolve()),
                  cache=str(args.cache.resolve()) if augmented else None,
                  physics=str(args.physics.resolve()) if continuous else None,
                  rgb_panel=str(args.rgb_panel.resolve()) if args.rgb_panel else None)
    began = time.monotonic()
    start = 0
    wall = 0.
    history = []
    best = (math.inf,) if not continuous else None
    best_step, best_file = None, None
    parent_step = None
    initial = None
    if args.resume:
        state = load(args.resume)
        if state["inputs"] != inputs or len(state["cuda_rng"]) != size:
            raise ValueError("Resume must preserve rank count, numerical batch and supervision inputs")
        model.restore(state)
        model.rms.copy_(state["rms"])
        optimizer.load_state_dict(state["optimizer"])
        torch.cuda.set_rng_state(state["cuda_rng"][rank], device)
        start, wall, history = state["step"], state["wall_seconds"], state["history"]
        best, best_step = tuple(state["best_key"]), state["best_step"]
        best_file = args.resume.parent / state["best_file"]
        parent_step = state["parent_step"]
        if folder.resolve() != args.resume.parent.resolve():
            local_best = folder / best_file.name
            if rank == 0:
                save(local_best, load(best_file))
            best_file = local_best
        elif rank == 0:
            for name in ("train", "metrics"):
                path = folder / f"{name}.jsonl"
                if path.exists():
                    lines = [line for line in path.read_bytes().splitlines(keepends=True)
                             if line.endswith(b"\n") and json.loads(line)["step"] <= start]
                    path.write_bytes(b"".join(lines))
        del state
        if start >= limit:
            raise ValueError("Resume budget must exceed the checkpoint update")
    elif augmented:
        state = load(args.source)
        model.restore(state)
        initial = state["validation"]
        parent_step = state["step"]
        del state

    if rank == 0:
        config = dict(**inputs, updates=limit, updates_per_epoch=updates_per_epoch,
                      source=str(args.source) if args.source else None,
                      resume=str(args.resume) if args.resume else None,
                      real_training_env_steps=0)
        if continuous:
            config["coverage_balance"] = data.coverage_balance
        (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    def validate(step):
        if continuous:
            row, _ = panel.measure(model, data, rank, size)
        else:
            row = categorical(model, data, rank, size)
        if rank == 0:
            if pixels:
                row.update(pixels(model.teacher, folder, step))
            record(folder / "metrics.jsonl", dict(step=step, **row))
        return row

    def checkpoint(step, row):
        nonlocal best, best_file, best_step
        key = selection_key(stage, row)
        improved = best is None or key < best
        previous_best = best_file
        if improved:
            best = key
            best_step = step
            best_file = folder / f"best-{step:05d}.pt"
        sample = dict(step=step, coverage_max_pp=row["coverage_max_pp"]) if continuous else dict(step=step, best_nll=best[0])
        history.append(sample)
        if args.profile:
            return
        states = [None] * size
        cuda_rng = torch.cuda.get_rng_state(device)
        if size > 1:
            dist.all_gather_object(states, cuda_rng)
        else:
            states[0] = cuda_rng
        if rank == 0:
            weights = dict(**model.checkpoint(), step=step, validation=row,
                           validation_action_nll=row["action_nll"])
            if improved:
                save(best_file, weights)
            save(latest, dict(**weights, optimizer=optimizer.state_dict(), rms=model.rms,
                              cuda_rng=states, inputs=inputs, history=history, best_file=best_file.name,
                              best_key=best, best_step=best_step, parent_step=parent_step,
                              wall_seconds=wall + time.monotonic() - began))
            if improved and previous_best is not None and previous_best.parent == folder:
                previous_best.unlink(missing_ok=True)
        if size > 1:
            dist.barrier(device_ids=[local])

    if not args.resume:
        if initial is None:
            initial = validate(0)
        elif rank == 0:
            record(folder / "metrics.jsonl", dict(step=0, **initial))
        # The historical categorical selection begins with the first trained checkpoint.
        if continuous:
            checkpoint(0, initial)

    reason = stopping_reason(stage, history, start, limit) if continuous and not args.profile else None
    completed = start
    for step in range(start + 1, (start if reason else limit) + 1):
        epoch, slot = divmod(step - 1, updates_per_epoch)
        if step == start + 1 or slot == 0:
            order = np.random.default_rng(SEED + epoch).permutation(rows)
        ids = order[slot * len(rows) // updates_per_epoch:(slot + 1) * len(rows) // updates_per_epoch][rank::size]
        groups = np.random.default_rng([SEED, step, rank, 84]).integers(8, size=len(ids)) if augmented else None
        batch = data.batch(ids, groups)
        lr = learning_rate(step - 1)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["multiplier"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, terms = runner(batch)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if rank == 0 and (step == 1 or step % 50 == 0 or args.profile):
            names = ("dynamics", "bc_mtp", "reward_mtp", "continue_mtp", "coverage")
            record(folder / "train.jsonl", dict(step=step, lr=lr, loss=loss.item(), grad_norm=norm.item(),
                                                **dict(zip(names, terms.tolist()))))
        del batch, loss, terms
        completed = step
        if step % VAL_EVERY == 0 or step == limit:
            row = validate(step)
            checkpoint(step, row)
            reason = stopping_reason(stage, history, step, limit)
            if reason and not args.profile:
                break

    if rank == 0 and not args.profile:
        selected = load(best_file)
        save(folder / "agent.pt", selected)
        image_weights = {key: value for key, value in selected["teacher"].items() if not key.startswith("agent_")}
        save(folder / "teacher.pt", dict(model=image_weights, step=best_step))
        selection = dict(stopped_step=completed, selected_step=best_step, validation=selected["validation"],
                         reason=reason, wall_seconds=wall + time.monotonic() - began,
                         parent_step=parent_step)
        (folder / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, description in (
        ("warmup", "Joint categorical BC, dynamics, reward and continuation"),
        ("initialize", "Fit frozen-CLS continuous BC and linear coverage initializers"),
        ("balance", "Joint continuous heads and coverage-balanced dynamics"),
        ("augment", "Continue the selected joint teacher with eight RGB orientations"),
    ):
        cli = stages.add_parser(name, help=description)
        cli.add_argument("--out", type=Path, required=True)
        cli.add_argument("--data", type=Path, default=DATA)
        sources = dict(warmup=FM, initialize=CHECKPOINTS / "warmup" / "agent.pt",
                       balance=CHECKPOINTS / "warmup" / "agent.pt",
                       augment=CHECKPOINTS / "balance-continued" / "agent.pt")
        cli.add_argument("--source", type=Path, default=sources[name])
        if name == "initialize":
            cli.add_argument("--device", default="cuda")
            cli.add_argument("--epochs", type=int, default=50)
            cli.add_argument("--feature-batch", type=int, default=256)
            continue
        cli.add_argument("--aux", type=Path, default=AUX)
        cli.add_argument("--peak-ranks", type=Path, default=PEAK_RANKS)
        cli.add_argument("--vae", type=Path, help="Wan2.1 VAE weights for the RGB panel")
        cli.add_argument("--rgb-panel", type=Path, help=f"Optional fixed RGB windows, e.g. {RGB_PANEL.name}")
        cli.add_argument("--updates", type=int)
        cli.add_argument("--batch", type=int, default=72, help="Decisions per rank. Augmentation uses global B432.")
        cli.add_argument("--resume", type=Path, help="Full latest.pt, with the selected predecessor beside it.")
        cli.add_argument("--profile", action="store_true", help="Run an independent short GPU check.")
        if name != "warmup":
            cli.add_argument("--physics", type=Path, default=PHYSICS)
        if name == "balance":
            cli.add_argument("--actor", type=Path, default=CHECKPOINTS / "initializers" / "bc.pt")
            cli.add_argument("--probe", type=Path, default=CHECKPOINTS / "initializers" / "coverage_probe.pt")
        if name == "augment":
            cli.add_argument("--cache", type=Path, default=VIEWS)
    args = parser.parse_args()
    if args.stage == "initialize":
        if min(args.epochs, args.feature_batch) < 1:
            parser.error("Epochs and feature batch must be positive")
        fit_initializers(args)
        return
    if args.updates is not None and not 1 <= args.updates <= HORIZON:
        parser.error("Update budget must fit the 20,000 update learning-rate schedule")
    if args.batch < 1:
        parser.error("Batch size must be positive")
    try:
        train(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
