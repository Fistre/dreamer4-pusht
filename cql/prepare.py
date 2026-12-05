"""Encode real transitions once using the frozen BC teacher. No imagined transitions."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train_rows(rows, labels, rows_sha256):
    ids = np.flatnonzero(rows["split"] == 0)
    starts = np.flatnonzero(rows["tick"][ids] == 0)
    if not len(starts) or starts[0] != 0:
        raise ValueError("Train split needs complete prefixes starting at the reset")
    end = rows["terminal"] | rows["truncated"] | rows["collection_cut"]
    reward = np.full(len(ids), np.nan)
    for begin, stop in zip(starts, np.r_[starts[1:], len(ids)], strict=True):
        ep = ids[begin:stop]
        if (not np.all(rows["episode"][ep] == rows["episode"][ep[0]])
                or not np.array_equal(rows["tick"][ep], np.arange(len(ep)))
                or not np.array_equal(rows["nxt"][ep[:-1]], rows["obs"][ep[1:]])
                or not end[ep[-1]] or end[ep[:-1]].any()):
            raise ValueError(f"Broken real episode at training row {ep[0]}")
        if labels is None:
            frames = np.r_[rows["obs"][ep[0]], rows["nxt"][ep]]
            # Only exact coverage labels (kind 1) are safe for an incremental reward.
            known = np.logical_and.accumulate(rows["coverage_kind"][frames] == 1)
            peaks = np.maximum.accumulate(rows["coverage"][frames])
            reward[begin:stop] = np.where(known[1:], np.diff(peaks), np.nan)
    if labels is not None:
        with np.load(labels, allow_pickle=False) as given:
            selected = given["row"]
            if str(given["rows_sha256"]) != rows_sha256 or not np.all(np.isin(selected, ids)):
                raise ValueError("Offline gain file does not match the train split")
            if not np.all(np.diff(selected) > 0):
                raise ValueError("Expected distinct ordered archive row IDs")
            reward[np.searchsorted(ids, selected)] = given["reward"]
    known = np.isfinite(reward)
    if not known.any() or (reward[known] < 0).any() or (reward[known] > 1).any():
        raise ValueError("No usable rewards or invalid episode-peak gain")
    return ids, starts, ids[known], reward[known].astype(np.float32)


@torch.inference_mode()
def prepare(args):
    from agent.model import AgentTeacher

    rows_path, frames_path = args.data / "rows.npz", args.data / "frames.npy"
    rows_sha = digest(rows_path)
    with np.load(rows_path, allow_pickle=False) as f:
        rows = dict(f)
    all_ids, starts, selected, gains = train_rows(rows, args.gains, rows_sha)
    frames = np.load(frames_path, mmap_mode="r", allow_pickle=False)
    end = rows["terminal"] | rows["truncated"] | rows["collection_cut"]
    frame_ids = np.sort(np.r_[rows["obs"][all_ids], rows["nxt"][all_ids[end[all_ids]]]])
    if np.any(np.diff(frame_ids) <= 0):
        raise ValueError("Frame identifiers must be unique across real training prefixes")
    joint = torch.load(args.joint, map_location="cpu", weights_only=True, mmap=True)
    teacher = AgentTeacher().to(args.device).eval().requires_grad_(False)
    teacher.load_state_dict(joint["teacher"])
    coverage = nn.Linear(512, 1).to(args.device).eval().requires_grad_(False)
    coverage.load_state_dict(joint["coverage"])
    states = np.empty((len(frame_ids), 513), dtype=np.float32)
    for i in range(0, len(states), args.batch):
        idx = frame_ids[i:i+args.batch]
        z = torch.as_tensor(frames[idx], device=args.device, dtype=torch.float32)
        with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=z.is_cuda):
            _, h = teacher.agent_context(z)
        h = h.float()
        states[i:i+len(idx)] = torch.cat((h, coverage(h).sigmoid()), dim=-1).cpu().numpy()
    for begin, stop in zip(starts, np.r_[starts[1:], len(all_ids)], strict=True):
        ep = all_ids[begin:stop]
        indices = np.searchsorted(frame_ids, np.r_[rows["obs"][ep], rows["nxt"][ep[-1]]])
        states[indices,-1] = np.maximum.accumulate(states[indices,-1])
    if not np.isfinite(states).all():
        raise FloatingPointError("Non-finite cached BC features")
    output = dict(state=torch.from_numpy(states), obs=torch.from_numpy(np.searchsorted(frame_ids, rows["obs"][selected])),
                  nxt=torch.from_numpy(np.searchsorted(frame_ids, rows["nxt"][selected])),
                  action=torch.from_numpy(rows["actions"][selected]), reward=torch.from_numpy(gains),
                  done=torch.from_numpy((rows["terminal"] | rows["truncated"])[selected]),
                  row=torch.from_numpy(selected), frame=torch.from_numpy(frame_ids),
                  phase2_sha256=digest(args.joint), rows_sha256=rows_sha, frames_sha256=digest(frames_path),
                  usable=len(selected), split="train (0) only", new_real_training_steps=0, imagined_steps=0,
                  sources={"train_rows": len(all_ids), "known_reward_rows": len(selected)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".pending")
    torch.save(output, tmp)
    tmp.replace(args.out)
    print(f"Cached {len(selected)} known-reward real transitions in {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("inputs/data"))
    parser.add_argument("--joint", type=Path, required=True)
    parser.add_argument("--gains", type=Path, help="Optional archived per-row true gains with exact reset history")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--device", default="cuda")
    prepare(parser.parse_args())
