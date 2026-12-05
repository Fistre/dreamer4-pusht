"""Held-out action, polygon coverage, and RGB endpoint readouts."""
import json
import math

import numpy as np
import torch
import torch.distributed as dist

from .rgb_metrics import flow_sample, locate, measure, noises, read_recorded_rgb, stats, t_geometry
from .supervision import global_sum

SEED = 523832


class Panel:
    def __init__(self, split, data, physics):
        if split not in (1,2):
            raise ValueError("Evaluation uses held-out episode splits only")
        with np.load(data/"rows.npz") as r:
            rows=np.flatnonzero(r["split"]==split)
            obs,nxt=r["obs"][rows],r["nxt"][rows]
            self.ids=np.unique(np.r_[obs,nxt])
            self.seeds=np.zeros(len(self.ids),dtype=np.int64)
            for frame in (obs,nxt):
                self.seeds[np.searchsorted(self.ids,frame)]=r["seed"][rows]
            demo=r["bc"][rows]
            self.action_ix=np.searchsorted(self.ids,obs[demo])
            self.action=r["actions"][rows[demo]]
            if np.max(np.abs(self.action))>=1:
                raise ValueError("Continuous BC validation targets must be inside (-1, 1)")
            self.demonstrations=len(np.unique(r["episode"][rows[demo]]))
        with np.load(physics) as archive:
            ix=np.searchsorted(archive["frame_id"],self.ids)
            if (ix >= len(archive["frame_id"])).any() or not np.array_equal(archive["frame_id"][ix],self.ids):
                raise ValueError("Missing true polygon coverage on the evaluation split")
            self.truth=archive["coverage"][ix].astype(np.float64)
        self.unique,self.group=np.unique(self.seeds,return_inverse=True)

    @torch.inference_mode()
    def measure(self,model,dataset,rank,size):
        result=torch.zeros((len(self.ids),5),dtype=torch.float32,device=dataset.device)
        for group in range(rank,(len(self.ids)+63)//64,size):
            ix=slice(group*64,(group+1)*64)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                h=model.teacher.agent_state(dataset.frame(self.ids[ix])).float()
            mu,ls=model.actor(h)
            result[ix]=torch.cat((model.coverage(h).sigmoid(),mu,ls.clamp(-5.,2.)),dim=-1)
        if size>1:
            dist.all_reduce(result)
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite coverage or continuous policy on held-out frames")
        result=result.double().cpu().numpy()
        pred=result[:,0]
        err=np.abs(pred-self.truth)
        per_scene=np.zeros(len(self.unique))
        np.maximum.at(per_scene,self.group,err)
        who=int(err.argmax())
        mu,ls=np.split(result[self.action_ix,1:],2,axis=1)
        a=self.action.astype(np.float64)
        nll=.5*((np.arctanh(a)-mu)*np.exp(-ls))**2+ls+.5*math.log(2*math.pi)+np.log1p(-a**2)
        mae=np.abs(np.tanh(mu)-a)
        bins={}
        edges=[0.,.2,.4,.6,.8,.95,1.]
        for lo,hi in zip(edges[:-1],edges[1:]):
            mask=(self.truth>lo)&(self.truth<=hi)
            if mask.any():
                bins[f"({lo},{hi}]"]=dict(n=int(mask.sum()),within2=int((err[mask]<=.02).sum()),
                                          mae_pp=float(100*err[mask].mean()))
        zeros=self.truth==0
        if zeros.any():
            bins["zero"]=dict(n=int(zeros.sum()),within2=int((err[zeros]<=.02).sum()),mae_pp=float(100*err[zeros].mean()))
        return dict(action_nll=float(nll.mean()),act_mae=float(mae.mean()),x_nll=float(nll[:,0].mean()),
                    y_nll=float(nll[:,1].mean()),actions=len(a),demonstrations=self.demonstrations,
                    frames=len(err),scenes=len(self.unique),frames_within2=int((err<=.02).sum()),
                    scenes_all_within2=int((per_scene<=.02).sum()),coverage_mae_pp=float(100*err.mean()),
                    coverage_p95_pp=float(100*np.quantile(err,.95)),coverage_max_pp=float(100*err[who]),
                    worst_frame=int(self.ids[who]),worst_seed=int(self.seeds[who]),worst_true=float(self.truth[who]),
                    worst_pred=float(pred[who]),by_true_coverage=bins),pred


class ValidationPixels:
    def __init__(self, dataset, codec, panel_path):
        panel = json.loads(panel_path.read_text())
        archive = panel["horizons"]["8"]
        groups = archive["groups_by_row"]
        uniform = np.setdiff1d(groups["uniform"], np.r_[groups["hard_negative"], groups["true_success"]])
        rng = np.random.default_rng(SEED)
        ids = np.concatenate([rng.choice(pool, size=4, replace=False)
                              for pool in (uniform, groups["hard_negative"], groups["true_success"])])
        self.rows = np.asarray(archive["rows"])[ids]
        r = dataset.data
        paths = self.rows[:, None] + np.arange(8)
        if not (np.all(r.split[paths] == 1) and np.all(r.episode[paths] == r.episode[self.rows, None])
                and np.array_equal(r.nxt[paths[:, :-1]],r.obs[paths[:, 1:]])):
            raise ValueError("RGB endpoints require eight consecutive held-out actions")
        self.z = dataset.frame(r.obs[self.rows])
        self.actions = torch.as_tensor(r.actions[paths], device=dataset.device)
        frames = read_recorded_rgb(dataset.path, r.nxt[paths[:, -1]])
        self.truth = [(locate(image), t_geometry(image)) for image in frames]
        self.rgb0 = read_recorded_rgb(dataset.path, r.obs[self.rows])
        self.rgb8 = frames
        self.noises = [noises(SEED,self.rows,j,dataset.device) for j in range(8)]
        self.codec = codec

    @torch.inference_mode()
    def __call__(self, teacher, out=None, step=0):
        z = self.z
        for j, noise in enumerate(self.noises):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                kv, _ = teacher.context(z)
                z = flow_sample(teacher, kv, self.actions[:, j], noise, 8)
        images = self.codec.decode_rgb(z)
        scored = [measure(truth, image, True) for truth, image in zip(self.truth,images)]
        if out is not None:
            from PIL import Image, ImageDraw
            canvas=Image.new("RGB",(672,700),"white")
            draw=ImageDraw.Draw(canvas)
            for j, label in enumerate(("Start RGB", "Recorded RGB at step 8", "Predicted RGB at step 8")):
                draw.text((224*j+6,3),label,fill="black")
            for j, index in enumerate((0,4,8)):
                for col, source in enumerate((self.rgb0,self.rgb8,images)):
                    canvas.paste(Image.fromarray(source[index]),(224*col,28+224*j))
            canvas.save(out/f"rgb_h8_{step:07d}.png")
        out=dict(rgb_h8_rows=self.rows.tolist(),rgb_h8_n=len(images))
        for key in ("pusher_center_px", "t_center_px", "t_angle_deg"):
            out["rgb_h8_"+key] = stats([x[key] for x in scored])
        return out


@torch.inference_mode()
def categorical(model, dataset, rank, size):
    r = dataset.data
    counts = torch.zeros(5, device=dataset.device, dtype=torch.float64)
    ids = dataset.validation[rank::size]
    for part in np.array_split(ids, max(1, math.ceil(len(ids) / 72))):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.teacher.agent_state(dataset.frame(r.obs[part]))
            logits = model.actor(h).float()
        target = model.actor._nearest_bin(torch.as_tensor(r.actions[part], device=dataset.device))
        nll = -logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        counts[:2] += nll.sum(0)
        counts[2:4] += (logits.argmax(-1) == target).sum(0)
        counts[4] += len(part)
    totals = global_sum(counts).tolist()
    return dict(action_nll=(totals[0]+totals[1])/(2*totals[4]),
                x_nll=totals[0]/totals[4], y_nll=totals[1]/totals[4],
                x_correct=int(totals[2]), y_correct=int(totals[3]), actions=int(totals[4]),
                demonstrations=int(len(np.unique(r.episode[dataset.validation]))))
