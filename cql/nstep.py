"""Build truncated five-step real-data Bellman targets, without crossing episode or label gaps."""
import numpy as np
import torch



def targets(cache, horizon, gamma, rows_path):
    row=cache["row"].numpy(); obs=cache["obs"].numpy(); nxt=cache["nxt"].numpy()
    reward=cache["reward"].numpy(); done=cache["done"].numpy()
    with np.load(rows_path,allow_pickle=False) as f:
        ep,tick,cut=f["episode"][row],f["tick"][row],f["collection_cut"][row]
    n=len(row)
    lookup=np.full(len(cache["frame"]),-1,dtype=np.int64)
    if len(np.unique(obs))!=n:raise ValueError("Ambiguous successor in offline archive")
    lookup[obs]=np.arange(n)
    ptr=np.arange(n);length=np.ones(n,dtype=np.int64);total=reward.astype(np.float64).copy()
    for _ in range(horizon-1):
        cand=lookup[nxt[ptr]]; valid=(cand>=0)&~done[ptr]&~cut[ptr]
        ids=np.flatnonzero(valid);next_row=cand[ids];old=ptr[ids]
        if not (np.array_equal(ep[next_row],ep[old]) and np.array_equal(tick[next_row],tick[old]+1)):
            raise ValueError("Noncontiguous multi-step target")
        total[ids]+=gamma**length[ids]*reward[next_row]
        length[ids]+=1;ptr[ids]=next_row
    discount=np.where(done[ptr],0.,gamma**length)
    assert np.isfinite(total).all() and np.all((length>=1)&(length<=horizon))
    return tuple(torch.as_tensor(v) for v in (total.astype(np.float32),discount.astype(np.float32),nxt[ptr],length))
