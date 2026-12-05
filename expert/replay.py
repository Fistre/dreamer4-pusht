"""Online RGB replay buffer, drift-controlled encoder publication, and Dreamer 4 episode export."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from expert.jepa import ACTION_STRIDE, CLSEncoder, HISTORY, IMAGE_SIDE, LATENT_DIM


PROBE_FRAMES = 1024
MEAN_COSINE_MIN = 0.99
P05_COSINE_MIN = 0.95
ENCODE_BATCH = 32


def running_peak_reward(coverage: float, prev_peak: float) -> tuple[float, float, bool]:
    """Compute running-peak online reward r_t = max(0, c_t - m_{t-1}) - 0.001 + 1[c_t > 0.95]."""
    win = bool(coverage > 0.95)
    new_peak = max(prev_peak, coverage)
    gain = max(0.0, coverage - prev_peak)
    reward = gain - 0.001 + (1.0 if win else 0.0)
    return reward, new_peak, win


class EpisodeRecord:
    def __init__(self, seed: int, reset_frame: np.ndarray, reset_coverage: float):
        self.seed = int(seed)
        self.frames: list[np.ndarray] = [np.asarray(reset_frame, dtype=np.uint8)]
        self.coverages: list[float] = [float(reset_coverage)]
        self.actions: list[np.ndarray] = []
        self.terminal = False
        self.truncated = False

    @property
    def steps(self) -> int:
        return len(self.actions)


class OnlineReplay:
    """FIFO transition buffer + intact episode history for SSL windows, 4-step FDM, and offline export."""

    def __init__(
        self,
        capacity: int = 150_000,
        *,
        image_side: int = IMAGE_SIDE,
        latent_dim: int = LATENT_DIM,
        device: torch.device | str = "cpu",
    ):
        self.capacity = capacity
        self.image_side = image_side
        self.latent_dim = latent_dim
        self.device = torch.device(device)

        max_frames = capacity + max(2048, capacity // 10)
        self.rgb = np.zeros((max_frames, image_side, image_side, 3), dtype=np.uint8)
        self.frame_age = np.zeros((max_frames,), dtype=np.int64)
        self.features = torch.zeros((max_frames, latent_dim), dtype=torch.float32, device=self.device)
        self.next_frame_slot = 0

        self.pairs = np.zeros((capacity, 2), dtype=np.int64)
        self.actions = np.zeros((capacity, 2), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.discounts = np.zeros((capacity, 1), dtype=np.float32)
        self.episode_ids = np.full((capacity,), -1, dtype=np.int64)
        self.ticks = np.zeros((capacity,), dtype=np.int32)

        self.size = 0
        self.total_steps = 0
        self.write_pos = 0
        self.episode_counter = 0

        self._active_episodes: dict[int, EpisodeRecord] = {}
        self._active_last_frame: dict[int, int] = {}
        self._active_ep_id: dict[int, int] = {}
        self.completed_episodes: list[EpisodeRecord] = []

    def _alloc_frame(self, frame: np.ndarray, embedding: torch.Tensor | None = None) -> int:
        fid = self.next_frame_slot
        self.next_frame_slot = (self.next_frame_slot + 1) % len(self.rgb)
        self.rgb[fid] = frame
        self.frame_age[fid] = self.total_steps
        if embedding is not None:
            self.features[fid] = embedding.detach().to(self.device)
        return fid

    def start_episode(
        self,
        lane: int,
        seed: int,
        reset_frame: np.ndarray,
        reset_coverage: float,
        embedding: torch.Tensor | None = None,
    ) -> int:
        fid = self._alloc_frame(reset_frame, embedding)
        ep_id = self.episode_counter
        self.episode_counter += 1
        self._active_episodes[lane] = EpisodeRecord(seed, reset_frame, reset_coverage)
        self._active_last_frame[lane] = fid
        self._active_ep_id[lane] = ep_id
        return fid

    def add_step(
        self,
        lane: int,
        action: np.ndarray,
        next_frame: np.ndarray,
        reward: float,
        coverage: float,
        terminated: bool,
        truncated: bool,
        next_embedding: torch.Tensor | None = None,
        gamma: float = 0.99,
    ) -> int:
        obs_fid = self._active_last_frame[lane]
        ep_id = self._active_ep_id[lane]
        ep = self._active_episodes[lane]
        tick = ep.steps

        nxt_fid = self._alloc_frame(next_frame, next_embedding)
        row = self.write_pos
        self.write_pos = (self.write_pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.total_steps += 1

        self.pairs[row] = (obs_fid, nxt_fid)
        self.actions[row] = np.clip(action, -0.999999, 0.999999)
        self.rewards[row, 0] = reward
        self.discounts[row, 0] = 0.0 if terminated else gamma
        self.episode_ids[row] = ep_id
        self.ticks[row] = tick

        ep.actions.append(self.actions[row].copy())
        ep.frames.append(np.asarray(next_frame, dtype=np.uint8))
        ep.coverages.append(float(coverage))
        self._active_last_frame[lane] = nxt_fid

        if terminated or truncated:
            ep.terminal = bool(terminated)
            ep.truncated = bool(truncated)
            self.completed_episodes.append(ep)
            del self._active_episodes[lane]
            del self._active_last_frame[lane]
            del self._active_ep_id[lane]
        return row

    def active_frame_ids(self) -> np.ndarray:
        if self.size == 0:
            return np.empty(0, dtype=np.int64)
        return np.unique(self.pairs[: self.size].ravel())

    def transition_batch(self, rows: np.ndarray) -> torch.Tensor:
        obs_ids = torch.as_tensor(self.pairs[rows, 0], device=self.device)
        nxt_ids = torch.as_tensor(self.pairs[rows, 1], device=self.device)
        act = torch.as_tensor(self.actions[rows], device=self.device)
        rew = torch.as_tensor(self.rewards[rows], device=self.device)
        disc = torch.as_tensor(self.discounts[rows], device=self.device)
        return torch.cat((self.features[obs_ids], act, self.features[nxt_ids], rew, disc), dim=1)

    def sample_transitions(self, batch_size: int, rng: np.random.Generator) -> torch.Tensor:
        rows = rng.integers(self.size, size=batch_size)
        return self.transition_batch(rows)

    def valid_window_starts(self, span: int) -> np.ndarray:
        """Find all start indices in [0, size) whose next `span` rows stay contiguous in one episode."""
        if self.size < span:
            return np.empty(0, dtype=np.int64)
        # Reconstruct chronological order across ring buffer
        if self.size < self.capacity:
            order = np.arange(self.size, dtype=np.int64)
        else:
            order = (self.write_pos + np.arange(self.capacity, dtype=np.int64)) % self.capacity
        windows = np.lib.stride_tricks.sliding_window_view(order, span)
        ep = self.episode_ids[windows]
        tk = self.ticks[windows]
        same_ep = np.all(ep == ep[:, :1], axis=1)
        contiguous = np.all(tk == tk[:, :1] + np.arange(span)[None, :], axis=1)
        return windows[same_ep & contiguous]

    def sample_four_step_batch(self, batch_size: int, rng: np.random.Generator) -> torch.Tensor:
        windows = self.valid_window_starts(4)
        if len(windows) == 0:
            raise ValueError("Replay has no intact 4-step windows yet")
        chosen = windows[rng.integers(len(windows), size=batch_size)]
        start_fids = torch.as_tensor(self.pairs[chosen[:, 0], 0], device=self.device)
        end_fids = torch.as_tensor(self.pairs[chosen[:, 3], 1], device=self.device)
        acts_4 = torch.as_tensor(self.actions[chosen].reshape(batch_size, 8), device=self.device)
        return torch.cat((self.features[start_fids], acts_4, self.features[end_fids]), dim=1)

    def sample_ssl_batch(
        self,
        batch_size: int,
        slot: int,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        span = HISTORY * ACTION_STRIDE
        windows = self.valid_window_starts(span)
        if len(windows) == 0:
            raise ValueError(f"Replay has no intact {span}-step SSL windows yet")
        chosen = windows[rng.integers(len(windows), size=batch_size)]
        frame_cols = np.column_stack(
            (
                self.pairs[chosen[:, ::ACTION_STRIDE], 0],
                self.pairs[chosen[:, -1], 1],
                self.pairs[chosen[:, slot * ACTION_STRIDE], 1],
            )
        )
        rgb = torch.as_tensor(self.rgb[frame_cols], device=self.device)
        acts = torch.as_tensor(
            self.actions[chosen].reshape(batch_size, HISTORY, ACTION_STRIDE, 2),
            device=self.device,
        )
        return rgb[:, :4], acts, rgb[:, 4]

    def all_exportable_episodes(self) -> list[EpisodeRecord]:
        out = list(self.completed_episodes)
        for lane in sorted(self._active_episodes):
            ep = self._active_episodes[lane]
            if ep.steps > 0:
                out.append(ep)
        return out


class EncoderPublisher:
    """Drift-controlled 5K / 10K CLS feature publication (mean cosine >= 0.99, p05 >= 0.95)."""

    def __init__(
        self,
        replay: OnlineReplay,
        online_encoder: CLSEncoder,
        behavior_encoder: CLSEncoder,
        *,
        probe_frames: int = PROBE_FRAMES,
        mean_min: float = MEAN_COSINE_MIN,
        p05_min: float = P05_COSINE_MIN,
    ):
        self.replay = replay
        self.online_encoder = online_encoder
        self.behavior_encoder = behavior_encoder
        self.probe_frames = probe_frames
        self.mean_min = mean_min
        self.p05_min = p05_min
        self.published_step = 0
        self.last_full: dict[str, float] = {}
        self.last_event: dict = {}

    def _is_stable(self, stats: dict[str, float]) -> bool:
        return bool(stats) and stats["mean"] >= self.mean_min and stats["p05"] >= self.p05_min

    @torch.no_grad()
    def _encode_ids(self, encoder: CLSEncoder, frame_ids: np.ndarray) -> torch.Tensor:
        outputs = []
        was_training = encoder.training
        encoder.eval()
        try:
            for start in range(0, len(frame_ids), ENCODE_BATCH):
                part = frame_ids[start : start + ENCODE_BATCH]
                imgs = torch.as_tensor(self.replay.rgb[part], device=self.replay.device)
                if len(imgs) < ENCODE_BATCH:
                    pad = imgs[-1:].expand(ENCODE_BATCH - len(imgs), -1, -1, -1)
                    imgs = torch.cat((imgs, pad), dim=0)
                outputs.append(encoder(imgs)[: len(part)])
        finally:
            encoder.train(was_training)
        return torch.cat(outputs, dim=0) if outputs else torch.empty((0, self.replay.latent_dim), device=self.replay.device)

    @torch.no_grad()
    def publish_all(self, step: int, reason: str = "initial") -> dict:
        t0 = time.monotonic()
        active = self.replay.active_frame_ids()
        if len(active) > 0:
            new_feats = self._encode_ids(self.online_encoder, active)
            idx = torch.as_tensor(active, device=self.replay.device)
            old_feats = self.replay.features[idx]
            if old_feats.abs().sum().item() > 0:
                cos = F.cosine_similarity(old_feats, new_feats).cpu().numpy()
                self.last_full = {
                    "mean": float(cos.mean()),
                    "p05": float(np.quantile(cos, 0.05)),
                    "frames": int(len(active)),
                }
            else:
                self.last_full = {"mean": 1.0, "p05": 1.0, "frames": int(len(active))}
            self.replay.features.index_copy_(0, idx, new_feats)
        self.behavior_encoder.load_state_dict(self.online_encoder.state_dict())
        self.behavior_encoder.eval()
        self.published_step = step
        self.last_event = {
            "step": step,
            "mode": "published",
            "reason": reason,
            "full": self.last_full,
            "seconds": time.monotonic() - t0,
        }
        return self.last_event

    @torch.no_grad()
    def consider(self, step: int, interval: int = 5000) -> dict:
        age = step - self.published_step
        if age not in (interval, 2 * interval):
            raise ValueError(f"Publication check at step {step} outside {interval}/{2 * interval} cadence")
        t0 = time.monotonic()
        active = self.replay.active_frame_ids()
        if age == interval and self._is_stable(self.last_full) and len(active) > 0:
            ordered = active[np.argsort(self.replay.frame_age[active], kind="stable")]
            k = min(self.probe_frames, len(ordered))
            bounds = np.linspace(0, len(ordered), k + 1, dtype=np.int64)
            rng = np.random.default_rng([125011, step, 3109])
            probe_ids = np.sort(ordered[rng.integers(bounds[:-1], bounds[1:])])
            new_probe = self._encode_ids(self.online_encoder, probe_ids)
            old_probe = self.replay.features[torch.as_tensor(probe_ids, device=self.replay.device)]
            cos = F.cosine_similarity(old_probe, new_probe).cpu().numpy()
            probe_stats = {
                "mean": float(cos.mean()),
                "p05": float(np.quantile(cos, 0.05)),
                "frames": int(len(probe_ids)),
            }
            if self._is_stable(probe_stats):
                self.last_event = {
                    "step": step,
                    "mode": "deferred",
                    "since_publication": age,
                    "probe": probe_stats,
                    "seconds": time.monotonic() - t0,
                }
                return self.last_event
            return self.publish_all(step, reason="probe_unstable")
        reason = "interval_limit" if age == 2 * interval else "previous_full_unstable"
        return self.publish_all(step, reason=reason)


def export_episodes(
    episodes: list[EpisodeRecord],
    out_dir: str | Path,
    *,
    select_shortest_wins: bool = True,
) -> Path:
    """Export collected episodes to (rgb.npy, signals.npz, export.json) for `data.prepare_episodes`."""
    if not episodes:
        raise ValueError("Cannot export an empty episode list")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    shortest_by_seed: dict[int, int] = {}
    if select_shortest_wins:
        for idx, ep in enumerate(episodes):
            if ep.terminal:
                prev = shortest_by_seed.get(ep.seed)
                if prev is None or ep.steps < episodes[prev].steps:
                    shortest_by_seed[ep.seed] = idx
    bc_indices = set(shortest_by_seed.values())

    frames_list: list[np.ndarray] = []
    actions_list: list[np.ndarray] = []
    coverage_list: list[np.ndarray] = []
    kind_list: list[np.ndarray] = []
    manifest_episodes: list[dict] = []

    for idx, ep in enumerate(episodes):
        if ep.steps < 1 or len(ep.frames) != ep.steps + 1:
            raise ValueError(f"Invalid episode {idx}: steps={ep.steps}, frames={len(ep.frames)}")
        cov = np.asarray(ep.coverages, dtype=np.float32)
        kind = np.ones((len(cov),), dtype=np.uint8)
        if ep.terminal:
            kind[-1] = 2
            cov[-1] = max(float(cov[-1]), 0.9501)
        if cov[0] > 0.95:
            kind[0] = 2
        frames_list.extend(ep.frames)
        actions_list.append(np.asarray(ep.actions, dtype=np.float32))
        coverage_list.append(cov)
        kind_list.append(kind)
        record = {
            "seed": int(ep.seed),
            "steps": int(ep.steps),
            "terminal": bool(ep.terminal),
            "bc": bool(idx in bc_indices),
        }
        if ep.steps == 300:
            record["truncated"] = True
        elif not ep.terminal:
            record["collection_cut"] = True
        manifest_episodes.append(record)

    rgb_arr = np.stack(frames_list, axis=0).astype(np.uint8)
    act_arr = np.concatenate(actions_list, axis=0).astype(np.float32)
    cov_arr = np.concatenate(coverage_list, axis=0).astype(np.float32)
    kind_arr = np.concatenate(kind_list, axis=0).astype(np.uint8)

    np.save(out_path / "rgb.npy", rgb_arr, allow_pickle=False)
    np.savez(out_path / "signals.npz", actions=act_arr, coverage=cov_arr, coverage_kind=kind_arr)
    export_json = out_path / "export.json"
    export_json.write_text(
        json.dumps(
            {
                "action_protocol": "relative32_v1",
                "rgb": "rgb.npy",
                "labels": "signals.npz",
                "episodes": manifest_episodes,
            },
            indent=2,
        )
        + "\n"
    )
    return export_json
