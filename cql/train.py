"""Continuous CQL(H) on real archived PushT transitions."""
import argparse
import copy
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from agent.policy import ContinuousActor, PeakActor
from agent.update import tanh_log_prob
from .prepare import digest

RECIPE = dict(
    method="continuous CQL(H), two residual critics",
    reward="positive increase of true archived episode maximum, including reset; no success bonus or time penalty",
    record="causal cumulative max of frozen sigmoid coverage estimates, including reset",
    budget=18_000_000, snapshot_every=1_000_000, batch=256, seed=125011,
    gamma=.99, tau=.005, actor_lr=3e-5, q_lr=3e-4, alpha_lr=3e-5,
    initial_alpha=.005, target_entropy=-2., cql_weight=1., cql_temperature=1.,
    cql_samples_per_proposal=10, lagrange=False, entropy_backup=False, max_backup=False,
    log_std_bounds=[-5., 2.], critic_autocast="bfloat16", real_training_steps=0,
    split="train (0), uniform with replacement over known-reward transitions",
    evaluation="deterministic tanh(mu) from PeakActor; official real mean per-episode post-action peak coverage",
    reference_cql="https://github.com/aviralkumar2907/CQL/blob/d67dbe9cf5d2b96e3b462b6146f249b3d6569796/d4rl/rlkit/torch/sac/cql.py",
)


class PeakQ(nn.Module):
    """The same 5×768 SAC critic with the peak record in place of its clock."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(513, 256), nn.LayerNorm(256), nn.Tanh())
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 768), nn.LayerNorm(768), nn.SiLU())
            for width in (258, 768, 768, 768, 768)
        )
        self.out = nn.Linear(768, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, state, actions):
        trunk = self.trunk(state)
        if actions.ndim == 3:
            trunk = trunk[:, None, :].expand(-1, actions.shape[1], -1)
        h = self.layers[0](torch.cat((trunk, actions), dim=-1))
        for layer in self.layers[1:]:
            h = h + layer(h)
        return self.out(h).squeeze(-1)


def actions(actor, state, rng, n=None):
    mean, log_std = actor(state)
    log_std = log_std.clamp(*RECIPE["log_std_bounds"])
    if n is not None:
        mean, log_std = mean[:, None, :], log_std[:, None, :]
    shape = mean.shape if n is None else (len(state), n, 2)
    noise = torch.randn(shape, device=state.device, generator=rng)
    raw = mean + log_std.exp() * noise
    return raw.tanh(), tanh_log_prob(mean, log_std, raw)


def q_values(critics, state, action):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=state.is_cuda):
        q = torch.stack([critic(state, action) for critic in critics])
    return q.float()


def cql_gap(q, log_density, temperature):
    # q[... , 0] is the archived action. All proposal values use the
    # current state, including actions sampled from the successor policy.
    return temperature * torch.logsumexp((q[..., 1:] - log_density) / temperature, dim=-1) - q[..., 0]


def start_models(device, recipe, bc):
    torch.manual_seed(recipe["seed"])
    actor = PeakActor()
    key = "trunk.0.weight"
    actor.load_state_dict(dict(bc, **{key: F.pad(bc[key], (0, 1))}))
    actor = actor.to(device)
    critic = nn.ModuleList([PeakQ(), PeakQ()]).to(device)
    target = copy.deepcopy(critic).eval().requires_grad_(False)
    log_alpha = nn.Parameter(torch.tensor(math.log(recipe["initial_alpha"]), device=device))
    opts = {
        "actor_opt": torch.optim.Adam(actor.parameters(), lr=recipe["actor_lr"], fused=True),
        "critic_opt": torch.optim.Adam(critic.parameters(), lr=recipe["q_lr"], fused=True),
        "alpha_opt": torch.optim.Adam([log_alpha], lr=recipe["alpha_lr"], fused=True),
    }
    return actor, critic, target, log_alpha, opts


def update(batch, models, rng, recipe, diagnostic=False, bc_anchor=None, critic_only=False):
    obs, nxt, archive_action, reward, done = batch[:5]
    target_obs, discount = (batch[5:] if len(batch)>5 else (nxt,recipe["gamma"]*(~done)))
    actor, critic, target, log_alpha, opts = models

    if critic_only:
        # Fixed policy evaluation. No Adam or temperature updates; retain the same action RNG draw.
        with torch.no_grad():
            _,logp=actions(actor,obs,rng)
        alpha=log_alpha.detach().exp()
        policy_loss=alpha_loss=reward.new_zeros(())
        opts["critic_opt"].zero_grad(set_to_none=True)
    else:
        policy_action, logp = actions(actor, obs, rng)
        alpha_loss = -(log_alpha * (logp.detach() + recipe["target_entropy"])).mean()
        opts["alpha_opt"].zero_grad(set_to_none=True)
        alpha_loss.backward()
        opts["alpha_opt"].step()
        alpha = log_alpha.detach().exp()

        opts["critic_opt"].zero_grad(set_to_none=True)
        opts["actor_opt"].zero_grad(set_to_none=True)
        critic.requires_grad_(False)
        policy_q = q_values(critic, obs, policy_action).min(dim=0).values
        policy_loss = (alpha * logp - policy_q).mean()
        if bc_anchor is not None:
            # KL is invariant under the common tanh map. Preserve the pretrained actor distribution.
            mu, ls = actor(obs)
            with torch.no_grad():
                prior_mu, prior_ls = bc_anchor(obs)
            ls = ls.clamp(-5.,2.)
            prior_ls = prior_ls.clamp(-5.,2.)
            log_ratio = (ls-prior_ls).double()
            mean_term = ((mu-prior_mu).double()*(-prior_ls.double()).exp()).square()
            kl = (0.5 * (mean_term + torch.expm1(2 * log_ratio)) - log_ratio).sum(-1).mean()
            policy_loss = policy_loss + recipe["bc_kl"] * kl
        policy_loss.backward()
        critic.requires_grad_(True)

    n = recipe["cql_samples_per_proposal"]
    with torch.no_grad():
        next_action, _ = actions(actor, target_obs, rng)
        next_value = q_values(target, target_obs, next_action).min(dim=0).values
        y = reward + discount * next_value
        current_action, current_logp = actions(actor, obs, rng, n)
        successor_action, successor_logp = actions(actor, nxt, rng, n)
        uniform_action = torch.rand(current_action.shape, device=obs.device, generator=rng) * 2 - 1
        uniform_logp = torch.full_like(current_logp, -2 * math.log(2.))
        proposals = torch.cat((archive_action[:, None, :], uniform_action, successor_action, current_action), dim=1)
        log_density = torch.cat((uniform_logp, successor_logp, current_logp), dim=1)

    values = q_values(critic, obs, proposals)
    bellman = (values[..., 0] - y).square().mean(dim=1)
    conservative = cql_gap(values, log_density, recipe["cql_temperature"]).mean(dim=1)
    critic_loss = (bellman + recipe["cql_weight"] * conservative).sum()
    torch._assert_async(torch.isfinite(critic_loss + policy_loss + alpha_loss), "Nonfinite CQL training loss")
    if diagnostic:
        q_weights = tuple(q.out.weight for q in critic)
        gap_grads = torch.autograd.grad(conservative.sum(), q_weights, retain_graph=True)
        before_target = [w.detach().clone() for w in target.parameters()]
        inputs = (y, reward, done)
        critic_receipt = dict(
            conservative_grad=[float(g.norm()) for g in gap_grads],
            terminal_target_error=float((inputs[0][inputs[2]] - inputs[1][inputs[2]]).abs().max())
                if inputs[2].any() else None,
            critic_has_actor_step_grad=any(p.grad is not None for p in critic.parameters()),
        )
    critic_loss.backward()
    if diagnostic:
        critic_receipt.update(
            actor_grad=0.0 if critic_only else gradient_norm(actor),
            critic_grad=[gradient_norm(q) for q in critic],
            target_grad=any(p.grad is not None for p in target.parameters()),
        )
    opts["critic_opt"].step()
    if not critic_only:
        opts["actor_opt"].step()
    with torch.no_grad():
        torch._foreach_lerp_(list(target.parameters()), list(critic.parameters()), recipe["tau"])
    if diagnostic:
        critic_receipt["target_ema_max_error"] = max(
            float((expected.lerp(updated.detach(), recipe["tau"]) - actual).abs().max())
            for expected, updated, actual in zip(before_target, critic.parameters(), target.parameters(), strict=True)
        )
        critic_receipt["target_max_change"] = max(
            float((actual - before).abs().max())
            for before, actual in zip(before_target, target.parameters(), strict=True)
        )
    else:
        critic_receipt = None
    return (
        torch.stack((critic_loss.detach(), *bellman.detach(), *conservative.detach(), policy_loss.detach(), alpha,
                     reward.mean(), values[..., 0].detach().mean(), y.mean(), logp.detach().mean())),
        critic_receipt,
    )


def gradient_norm(model):
    return float(torch.stack([p.grad.detach().float().norm().square() for p in model.parameters()]).sum().sqrt())


def save(path, payload):
    temp = path.with_suffix(".pending")
    torch.save(payload, temp)
    temp.replace(path)


def checkpoint(models, config, step, draws, elapsed):
    actor, *_ = models
    return dict(actor=actor.state_dict(), config=config, step=step, imagined_steps=0, archive_draws=draws, wall_s=elapsed)


def full_state(models, rng, ck):
    _, critic, target, log_alpha, opts = models
    return ck | dict(critic=critic.state_dict(), target=target.state_dict(), log_alpha=log_alpha.detach(),
                     rng=rng.get_state(), **{name: opt.state_dict() for name, opt in opts.items()})


def restore(path, models, rng, config):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if ck["config"] != config or ck["imagined_steps"] != 0:
        raise ValueError("Resume checkpoint differs from this offline CQL recipe")
    actor, critic, target, log_alpha, opts = models
    for name, module in (("actor", actor), ("critic", critic), ("target", target)):
        module.load_state_dict(ck[name])
    for name, opt in opts.items():
        opt.load_state_dict(ck[name])
    log_alpha.data.copy_(ck["log_alpha"])
    rng.set_state(ck["rng"])
    return ck


def report(path, record):
    serialized = json.dumps(record, allow_nan=False)
    with path.open("a") as stream:
        stream.write(serialized + "\n")
    print(serialized, flush=True)


def run(args):
    if args.stop_after_updates is not None and not 0 < args.stop_after_updates <= RECIPE["budget"] // RECIPE["batch"]:
        raise ValueError("Requested updates are outside the available replay budget")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "latest.pt").exists() and args.resume is None:
        raise FileExistsError("Use --resume or choose a fresh run directory")

    archive = torch.load(args.data, map_location="cpu", weights_only=True, mmap=True)
    if (archive["new_real_training_steps"] != 0 or archive["imagined_steps"] != 0
            or archive["split"] != "train (0) only"):
        raise ValueError("Expected only the frozen real train archive")
    if digest(args.joint) != archive["phase2_sha256"]:
        raise ValueError("Prepared features disagree with current frozen CLS and BC checkpoint")
    joint = torch.load(args.joint, map_location="cpu", weights_only=True, mmap=True)
    config = RECIPE | dict(
        phase2=str(args.joint), data=str(args.data), phase2_step=joint["step"], phase2_sha256=archive["phase2_sha256"],
        rows_sha256=archive["rows_sha256"], frames_sha256=archive["frames_sha256"], eligible_rows=archive["usable"],
        support=archive["sources"], terminal_bootstrap=False, timeout_bootstrap=False, collection_cut_bootstrap=True,
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
    )
    if args.critic_warmup:config.update(critic_only_updates=args.critic_warmup, warmup_actor="fixed BC; entropy temperature fixed")
    if args.nstep!=1:config["real_backup_horizon"] = args.nstep
    if args.cql_weight is not None:config["cql_weight"] = args.cql_weight
    if args.bc_kl:config.update(bc_kl=args.bc_kl,bc_kl_direction="current to frozen D4 BC, pre-tanh exact Gaussian")
    if args.select_on_fixed50:
        if args.stop_after_updates is None or (args.stop_after_updates-args.critic_warmup) % 644:
            raise ValueError("Each early-stop stage must end at an integer multiple of 644 updates")
        config.update(selection_panel="fixed50_real_mean_episode_peak",snapshot_every=644*256,
                      selection_patience=2,selection_min_gain_pp=1.,selection_baseline="same frozen BC",
                      budget_semantics="safety ceiling; manual decision at each 164864 draws")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    models = start_models(device, config, joint["actor"])
    anchor = copy.deepcopy(models[0]).eval().requires_grad_(False) if config.get("bc_kl") else None
    rng = torch.Generator(device=device).manual_seed(config["seed"] + 1)
    x, obs, nxt, action, reward, done = [
        archive[key].to(device) for key in ("state", "obs", "nxt", "action", "reward", "done")
    ]
    multi=None
    if args.nstep!=1:
        from .nstep import targets
        sums,discounts,successor,lengths=targets(archive,args.nstep,config["gamma"],args.rows)
        multi=tuple(t.to(device) for t in (sums,discounts,successor))
        print("Real backup lengths:",lengths.bincount().tolist(),flush=True)
    if x.ndim != 2 or x.shape[1] != 513 or action.shape != (len(reward), 2) or len(reward) != archive["usable"]:
        raise ValueError("Invalid cached CQL observations or action/reward alignment")
    if args.diagnose:
        reference_bc = ContinuousActor()
        reference_bc.load_state_dict(joint["actor"])
        reference_bc.to(device).eval()
        with torch.no_grad():
            reference = torch.cat(reference_bc(x[:32, :512].contiguous()), dim=-1)
            initial = torch.cat(models[0](x[:32]), dim=-1)
            init_error = float((reference - initial).abs().max())
        if init_error > 1e-6:
            raise ValueError(f"PeakActor BC initialization error {init_error}")
        report(out / "train.jsonl", dict(bc_initialization_max_error=init_error))
        diagnostic_terminal = torch.nonzero(done).flatten()[:1]

    step, draws, prior_s = 0, 0, 0.
    if args.resume is not None:
        ck = restore(args.resume, models, rng, config)
        step, draws, prior_s = ck["step"], ck["archive_draws"], ck["wall_s"]
        del ck
    elif args.stop_after_updates is None:
        save(out / "actor_0000000.pt", checkpoint(models, config, 0, 0, 0.))
    milestones = config["snapshot_every"]
    budget = config["budget"]
    measure_every = args.log_every
    columns = ("critic_loss", "bellman_q1", "bellman_q2", "cql_gap_q1", "cql_gap_q2", "actor_loss",
               "entropy_alpha", "reward", "archived_q", "bellman_target", "policy_log_prob")
    totals = torch.zeros(len(columns), device=device)
    since_log = 0
    torch.cuda.synchronize()
    started = last = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    while draws < budget and (args.stop_after_updates is None or step < args.stop_after_updates):
        count = min(config["batch"], budget - draws)
        index = torch.randint(len(reward), (count,), device=device, generator=rng)
        if args.diagnose and step == 5:
            # Guarantee a true episode boundary participates in the profile check.
            index[-1:] = diagnostic_terminal
        batch = x[obs[index]], x[nxt[index]], action[index], reward[index], done[index]
        if multi is not None:
            sums,discounts,successor=multi
            batch=(batch[0],batch[1],batch[2],sums[index],done[index],x[successor[index]],discounts[index])
        values, diagnostics = update(batch, models, rng, config,
                                     diagnostic=args.diagnose and step == 5, bc_anchor=anchor, critic_only=step<args.critic_warmup)
        totals += values
        since_log += 1
        previous = draws
        step, draws = step + 1, draws + count
        milestone = draws // milestones * milestones if draws // milestones > previous // milestones else None
        if args.critic_warmup:
            post_updates=step-args.critic_warmup
            milestone=draws if post_updates>0 and post_updates%644==0 else None
        end = draws == budget or step == args.stop_after_updates
        if diagnostics is not None:
            report(out / "train.jsonl", dict(step=step, archive_draws=draws, profile_diagnostics=diagnostics))
        if step % measure_every == 0 or milestone is not None or end:
            readings = (totals / since_log).tolist()
            now = time.monotonic()
            if not all(math.isfinite(v) for v in readings):
                raise FloatingPointError(f"CQL loss or value became nonfinite at step {step}")
            elapsed = prior_s + now - started
            report(out / "train.jsonl", dict(step=step, archive_draws=draws, wall_s=elapsed,
                updates_per_s=since_log / (now - last), final_batch=count,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, **dict(zip(columns, readings, strict=True))))
            totals.zero_()
            since_log, last = 0, now
        if args.critic_warmup and step==args.critic_warmup:
            initial=dict(joint["actor"])
            initial["trunk.0.weight"]=F.pad(initial["trunk.0.weight"],(0,1))
            assert all(torch.equal(current.detach().cpu(),initial[key]) for key,current in models[0].state_dict().items())
            assert not models[-1]["actor_opt"].state and not models[-1]["alpha_opt"].state
            print("Warmup verified: every actor tensor equals initial BC and both Adam states are empty",flush=True)
        if milestone is not None or end:
            result = checkpoint(models, config, step, draws, elapsed)
            if milestone is not None:
                save(out / f"actor_{milestone:07d}.pt", result)
            save(out / "latest.pt", full_state(models, rng, result))
            if draws == budget:
                (out / "summary.json").write_text(json.dumps(dict(step=step, archive_draws=draws,
                    imagined_steps=0, real_training_steps=0, wall_s=elapsed,
                    checkpoint=str(out / f"actor_{budget:07d}.pt"), full_checkpoint=str(out / "latest.pt")),
                    indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--joint", type=Path, required=True, help="Selected D4 BC and encoder checkpoint")
    parser.add_argument("--rows", type=Path, default=Path("inputs/data/rows.npz"), help="Only used by the five-step ablation")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-updates", type=int, help="For short profiles and manual continuation")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--critic-warmup",type=int,default=0)
    parser.add_argument("--nstep",type=int,choices=(1,5),default=1)
    parser.add_argument("--cql-weight",type=float)
    parser.add_argument("--bc-kl",type=float,default=0.)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--select-on-fixed50",action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
