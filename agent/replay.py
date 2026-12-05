"""Select certified replay starts and reconstruct their causal coverage records."""
import numpy as np
import torch
import torch.distributed as dist

from .policy import agent_context

HORIZON = 300
VALID_SEED = 26090303
LABEL_FILES = ("archived_peak_ranks.npz", "archived_peak_ranks_validation.npz")


def prefix_starts(rows, train, ranks, archived_after=None):
    """For each legal start, return the maximum credited rank before its action."""
    obs, nxt, episode, tick = (rows[k] for k in ("obs", "nxt", "episode", "tick"))
    terminal = rows["terminal"].astype(bool)
    timeout = rows["truncated"].astype(bool)
    cut = rows["collection_cut"].astype(bool)
    train = train[np.lexsort((tick[train], episode[train]))]
    starts, peaks = [], []
    live = False
    previous = None
    for i in train:
        if previous is None or episode[i] != episode[previous]:
            live = tick[i] == 0
            if live:
                peak = int(ranks[obs[i]])
                if not 0 <= peak <= 5:
                    raise ValueError("Missing or invalid resolved reset coverage rank")
        else:
            if tick[i] <= tick[previous]:
                raise ValueError("Duplicate tick within a training episode")
            live = (live and not cut[previous] and tick[i] == tick[previous] + 1
                    and obs[i] == nxt[previous])
        if live and 0 <= tick[i] < HORIZON:
            starts.append(i)
            peaks.append(peak)
            if not terminal[i]:
                if archived_after is None:
                    # An official nonterminal post-step proves coverage <= .95,
                    # including when a probe incorrectly exceeds it.
                    next_rank = int(ranks[nxt[i]])
                    if not 0 <= next_rank <= 5:
                        raise ValueError("Missing or invalid resolved post-step coverage rank")
                    peak = max(peak, min(next_rank, 4))
                else:
                    next_peak = int(archived_after[i])
                    if not peak <= next_peak <= max(4, peak):
                        raise ValueError("Recovered nonterminal prefix rank inconsistent with prior peak")
                    peak = next_peak
            live = not (terminal[i] or timeout[i] or tick[i] == HORIZON - 1)
        previous = i
    if not starts:
        raise ValueError("No training starts with complete reset prefixes")
    starts = np.asarray(starts, dtype=np.int64)
    return starts, np.asarray(peaks, dtype=np.int64), HORIZON - tick[starts].astype(np.int64)


def load_archived_peaks(rows, source, path):
    resets = rows["obs"][source[rows["tick"][source] == 0]]
    with np.load(path, allow_pickle=False) as archived:
        if not np.array_equal(source, archived["row"]) or not np.array_equal(resets, archived["reset_frame"]):
            raise ValueError("Recovered peak-label row and reset frame IDs do not match training")
        reset, after = archived["reset_lo"], archived["peak_lo"]
        if (not np.array_equal(reset, archived["reset_hi"]) or not np.array_equal(after, archived["peak_hi"])
                or np.any(reset > 5) or np.any(after > 5)):
            raise ValueError("Archived peak labels must certify exact ranks for these rows")
        if np.any(after[rows["terminal"][source]] != 5):
            raise ValueError("An archived successful transition lacks the terminal peak rank")
    ranks = np.full(len(rows["coverage_kind"]), -1, dtype=np.int8)
    ranks[resets] = reset
    peaks = np.full(len(rows["obs"]), -1, dtype=np.int8)
    peaks[source] = after
    return ranks, peaks


def before_coverage_threshold(rows, source, archived_peaks):
    """Keep starts before the first recorded post-action crossing of 60% coverage."""
    ranks, after = load_archived_peaks(rows, source, archived_peaks)
    row_ids, peak, remaining = prefix_starts(rows, source, ranks, after)
    # Reset alone does not end a game. For an already-over-threshold
    # reset, only post-action labels can certify later reachable starts.
    keep=peak < 3
    by_row=np.full(len(rows["obs"]),-1,dtype=np.int64)
    by_row[row_ids]=np.arange(len(row_ids))
    for root in row_ids[(rows["tick"][row_ids]==0) & (peak>=3)]:
        episode_rows=row_ids[rows["episode"][row_ids]==rows["episode"][root]]
        for row in episode_rows:
            keep[by_row[row]]=True
            frame=rows["nxt"][row]
            if rows["coverage_kind"][frame]!=1 or rows["coverage"][frame]>=.60:
                break
    row_ids, remaining = row_ids[keep], remaining[keep]
    return rows["obs"][row_ids], remaining


def prefix_plan(rows, ids, episodes):
    """Ordered contiguous root prefixes, including reset and the start observation."""
    needed = set(map(int, ids))
    selected_frame = np.zeros(int(rows["obs"].max()) + 1, dtype=bool)
    selected_frame[ids] = True
    groups = []
    indices = np.flatnonzero(np.isin(rows["episode"], np.unique(episodes)))
    indices = indices[np.lexsort((rows["tick"][indices], rows["episode"][indices]))]
    for group in np.split(indices, np.flatnonzero(np.diff(rows["episode"][indices])) + 1):
        frames = rows["obs"][group]
        selected = np.flatnonzero(selected_frame[frames])
        if not len(selected):
            continue
        group = group[:selected[-1]+1]
        if (not np.array_equal(rows["tick"][group], np.arange(len(group)))
                or not np.array_equal(rows["nxt"][group[:-1]], rows["obs"][group[1:]])
                or any(rows[key][group[:-1]].any() for key in ("terminal","truncated","collection_cut"))):
            raise ValueError("Archived root lacks an uninterrupted reset prefix")
        groups.append(rows["obs"][group])
    ordered = np.concatenate(groups)
    if len(np.unique(ordered)) != len(ordered) or not needed.issubset(ordered.tolist()):
        raise ValueError("Ambiguous or missing archived root")
    return groups


@torch.no_grad()
def load(wm, device, rank, size, *, rows_path, frames_path, labels_dir, limit=None):
    with np.load(rows_path, allow_pickle=False) as source:
        rows = {key: source[key] for key in ("obs", "nxt", "episode", "tick", "terminal", "truncated", "collection_cut")}
        if rank == 0:
            rows.update({key: source[key] for key in ("coverage", "coverage_kind", "split")})
    archive = np.load(frames_path, mmap_mode="r", allow_pickle=False)
    if archive.shape[1:] != (16, 28, 28) or archive.dtype != np.float16:
        raise ValueError("Expected archived float16 Wan latents with shape [N,16,28,28]")
    pools = {}
    for split, label_file in enumerate(LABEL_FILES):
        selection = [None]
        if rank == 0:
            indices = np.flatnonzero(rows["split"] == split)
            ids, remaining = before_coverage_threshold(rows, indices, labels_dir / label_file)
            if split == 1:
                chosen = np.random.default_rng(VALID_SEED).choice(len(ids), 1024, replace=False)
                ids, remaining = ids[chosen], remaining[chosen]
            if limit is not None:
                ids, remaining = ids[:limit], remaining[:limit]
            episodes = np.full(len(archive), -1, dtype=np.int64)
            episodes[rows["obs"]] = rows["episode"]
            selection[0] = ids, remaining, episodes[ids]
        if size > 1:
            dist.broadcast_object_list(selection, src=0, device=device)
        ids, remaining, episodes = selection[0]
        if (episodes < 0).any() or (remaining <= 0).any():
            raise ValueError("Each archived start must belong to a live episode")
        frames = torch.empty((len(ids), 16, 28, 28), dtype=torch.float16, device=device)
        for first in range(0, len(ids), 4096):
            chunk = frames[first:first + 4096]
            if rank == 0:
                chunk.copy_(torch.from_numpy(archive[ids[first:first + len(chunk)]]))
            if size > 1:
                dist.broadcast(chunk, src=0)
        groups = prefix_plan(rows, ids, episodes)
        ordered = np.concatenate(groups)
        prediction = torch.zeros(len(ordered), device=device)
        for first in range(rank * 96, len(ordered), size * 96):
            sl = slice(first, first + 96)
            frame = torch.as_tensor(archive[ordered[sl]], device=device).float()
            _, h = agent_context(wm[0], frame)
            prediction[sl] = wm[2](h).flatten().sigmoid()
        if size > 1:
            dist.all_reduce(prediction)
        values = prediction.cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite prefix coverage")
        records = np.empty(len(archive), dtype=np.float32)
        offset = 0
        for group in groups:
            records[group] = np.maximum.accumulate(values[offset:offset + len(group)])
            offset += len(group)
        pools[split] = frames, torch.as_tensor(remaining, device=device), ids, episodes, torch.as_tensor(records[ids], device=device)
    return pools
