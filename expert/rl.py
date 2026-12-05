"""Online off-policy SAC and MBPO (+ 4-step FDM auxiliary supervision) in published CLS space.

Implements the exact architectures used in the zero-demonstration PushT benchmark:
- 5x768 Residual MLP Actor and 5-head Ensemble Critics (random 2-of-5 target minimum)
- Deterministic 1-step CLS latent world model (OneStepWorld) with least-squares shrinkage calibration
- 4-step real-window FDM residual head (FourStepAuxHead) sharing OneStepWorld.state_norm and trunk
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from expert.jepa import ActionChunkEmbedder, LATENT_DIM


GAMMA = 0.99
TIME_COST = 0.001
GAIN_SCALE = 1.0
GAIN_UNIT = 0.05
FIT_EVERY_Q = 16
IMAGINED_PAIRS = 128
CALIBRATION_WINDOW = 4096


class ResidualActor(nn.Module):
    """Tanh-Gaussian policy over 256-D published CLS embeddings (5x768 residual MLP)."""

    def __init__(self, state_dim: int = LATENT_DIM, hidden_dim: int = 768, depth: int = 5, action_dim: int = 2):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(state_dim, state_dim), nn.LayerNorm(state_dim), nn.Tanh())
        dims = (state_dim,) + (hidden_dim,) * (depth - 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(in_d, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
            for in_d in dims
        )
        self.out = nn.Linear(hidden_dim, 2 * action_dim)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks[0](self.trunk(z))
        for block in self.blocks[1:]:
            h = h + block(h)
        return self.out(h).chunk(2, dim=-1)

    def sample(self, z: torch.Tensor, noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self(z)
        log_std = log_std.clamp(-5.0, 2.0)
        eps = torch.randn_like(mu) if noise is None else noise
        pre_tanh = mu + log_std.exp() * eps
        log_prob = (
            -0.5 * (eps.square() + math.log(2.0 * math.pi))
            - log_std
            - 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        )
        return pre_tanh.tanh(), log_prob.sum(dim=-1, keepdim=True)

    @torch.no_grad()
    def act(self, z: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if deterministic:
            return self(z)[0].tanh()
        return self.sample(z)[0]


class EnsembleLayer(nn.Module):
    """Batched affine + LayerNorm + SiLU evaluated across all 5 critic heads via baddbmm."""

    def __init__(self, in_dim: int, out_dim: int, layernorm: bool = True, num_heads: int = 5):
        super().__init__()
        linears = [nn.Linear(in_dim, out_dim) for _ in range(num_heads)]
        self.weight = nn.Parameter(torch.stack([layer.weight.T.detach() for layer in linears]).contiguous())
        self.bias = nn.Parameter(torch.stack([layer.bias.detach() for layer in linears])[:, None, :])
        self.layernorm = layernorm
        if layernorm:
            self.gamma = nn.Parameter(torch.ones(num_heads, 1, out_dim))
            self.offset = nn.Parameter(torch.zeros(num_heads, 1, out_dim))

    def forward(self, x: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        def select(param: torch.Tensor) -> torch.Tensor:
            return param if ids is None else param.index_select(0, ids)

        w = select(self.weight)
        h = torch.baddbmm(select(self.bias), x.expand(len(w), -1, -1), w)
        if self.layernorm:
            h = F.layer_norm(h, (h.shape[-1],)) * select(self.gamma) + select(self.offset)
            h = F.silu(h)
        return h


class EnsembleCritics(nn.Module):
    """5-head residual Q-ensemble over published CLS state and normalized 2-D action."""

    def __init__(
        self,
        state_dim: int = LATENT_DIM,
        action_dim: int = 2,
        hidden_dim: int = 768,
        depth: int = 5,
        num_heads: int = 5,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.trunk = nn.Sequential(nn.Linear(state_dim, state_dim), nn.LayerNorm(state_dim), nn.Tanh())
        dims = (state_dim + action_dim,) + (hidden_dim,) * (depth - 1)
        self.layers = nn.ModuleList(EnsembleLayer(in_d, hidden_dim, True, num_heads) for in_d in dims)
        self.out = EnsembleLayer(hidden_dim, 1, False, num_heads)

    def forward(self, z: torch.Tensor, action: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        x = torch.cat((self.trunk(z), action), dim=-1).unsqueeze(0)
        h = self.layers[0](x, ids)
        for layer in self.layers[1:]:
            h = h + layer(h, ids)
        return self.out(h, ids)


class OneStepWorld(nn.Module):
    """1-step deterministic CLS latent residual, running-peak gain, and terminal success model."""

    def __init__(
        self,
        ssl_action_embedder: ActionChunkEmbedder | None = None,
        state_dim: int = LATENT_DIM,
        action_dim: int = 2,
        trunk_dim: int = 384,
        gain_scale: float = GAIN_SCALE,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gain_scale = gain_scale
        if ssl_action_embedder is not None:
            src = ssl_action_embedder.patch_embed
            self.action_input = nn.Linear(action_dim, src.out_channels)
            with torch.no_grad():
                self.action_input.weight.copy_(src.weight[:, :action_dim, 0])
                self.action_input.bias.copy_(src.bias)
            self.action_layers = copy.deepcopy(ssl_action_embedder.embed)
            action_emb_dim = ssl_action_embedder.embed[-1].out_features
        else:
            self.action_input = nn.Linear(action_dim, trunk_dim)
            self.action_layers = nn.Sequential(nn.LayerNorm(trunk_dim), nn.SiLU(), nn.Linear(trunk_dim, state_dim))
            action_emb_dim = state_dim

        self.state_norm = nn.LayerNorm(state_dim)
        self.trunk = nn.Sequential(
            nn.Linear(state_dim + action_emb_dim, trunk_dim),
            nn.LayerNorm(trunk_dim),
            nn.SiLU(),
            nn.Linear(trunk_dim, trunk_dim),
            nn.LayerNorm(trunk_dim),
            nn.SiLU(),
        )
        self.delta = nn.Linear(trunk_dim, state_dim)
        self.events = nn.Linear(trunk_dim, 3)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        nn.init.zeros_(self.events.weight)
        with torch.no_grad():
            self.events.bias.copy_(torch.tensor([math.log(0.01 / 0.99), 0.0, -9.0]))
        self.register_buffer("observed_success", torch.zeros(()))
        self.register_buffer("calibration", torch.zeros(4))

    def forward(self, z: torch.Tensor, action: torch.Tensor):
        act_emb = self.action_layers(self.action_input(action))
        h = self.trunk(torch.cat((self.state_norm(z), act_emb), dim=1))
        gain_logit, size_raw, terminal_logit = self.events(h).split(1, dim=1)
        size = GAIN_UNIT * F.softplus(size_raw)
        return self.delta(h), gain_logit, size, terminal_logit

    def weights(self) -> torch.Tensor:
        num, den = self.calibration.reshape(2, 2).unbind(1)
        return (num / den.clamp_min(1e-12)).clamp(0.0, 1.0)

    def predict(self, z: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        delta, gain_logit, size, terminal_logit = self(z, action)
        terminal = terminal_logit.sigmoid() * self.observed_success
        state_weight, gain_weight = self.weights().unbind()
        reward = gain_weight * gain_logit.sigmoid() * size.clamp(max=self.gain_scale) - TIME_COST + terminal
        return z + state_weight * delta, reward, terminal

    @torch.no_grad()
    def moments(self, batch: torch.Tensor) -> torch.Tensor:
        d = self.state_dim
        z, action, next_z, reward, discount = batch.split((d, self.action_dim, d, 1, 1), dim=1)
        delta, gain_logit, size, _ = self(z, action)
        gain = gain_logit.sigmoid() * size.clamp(max=self.gain_scale)
        real_gain = (reward + TIME_COST - (discount == 0).to(reward.dtype)).clamp_min(0.0)
        return torch.stack(
            (
                (delta * (next_z - z)).mean(),
                delta.square().mean(),
                (gain * real_gain).mean(),
                gain.square().mean(),
            )
        )

    def fit_loss(self, batch: torch.Tensor) -> torch.Tensor:
        d = self.state_dim
        z, action, next_z, reward, discount = batch.detach().split((d, self.action_dim, d, 1, 1), dim=1)
        terminal = (discount == 0).to(z.dtype)
        with torch.no_grad():
            self.observed_success.copy_(torch.maximum(self.observed_success, terminal.amax()))
        gain = (reward + TIME_COST - terminal).clamp_min(0.0)
        positive = (gain > 1e-7).to(z.dtype)
        delta, gain_logit, size, terminal_logit = self(z, action)
        target_delta = next_z - z
        state_loss = F.mse_loss(delta, target_delta) / target_delta.square().mean().clamp_min(1e-4)
        gain_loss = F.binary_cross_entropy_with_logits(gain_logit, positive)
        size_err = F.smooth_l1_loss(size / GAIN_UNIT, gain / GAIN_UNIT, reduction="none")
        size_loss = (positive * size_err).sum() / positive.sum().clamp_min(1.0)
        done_loss = F.binary_cross_entropy_with_logits(terminal_logit, terminal)
        return state_loss + gain_loss + size_loss + done_loss


class FourStepAuxHead(nn.Module):
    """4-step real-window FDM residual head sharing OneStepWorld.state_norm and trunk."""

    def __init__(
        self,
        ssl_action_embedder: ActionChunkEmbedder | None = None,
        state_dim: int = LATENT_DIM,
        horizon_actions_dim: int = 8,
        trunk_dim: int = 384,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.horizon_actions_dim = horizon_actions_dim
        if ssl_action_embedder is not None:
            src = ssl_action_embedder.patch_embed
            self.action_input = nn.Linear(horizon_actions_dim, src.out_channels)
            with torch.no_grad():
                self.action_input.weight.copy_(src.weight[:, :horizon_actions_dim, 0])
                self.action_input.bias.copy_(src.bias)
            self.action_layers = copy.deepcopy(ssl_action_embedder.embed)
        else:
            self.action_input = nn.Linear(horizon_actions_dim, trunk_dim)
            self.action_layers = nn.Sequential(nn.LayerNorm(trunk_dim), nn.SiLU(), nn.Linear(trunk_dim, state_dim))
        self.delta = nn.Linear(trunk_dim, state_dim)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, world: OneStepWorld, z: torch.Tensor, actions_4: torch.Tensor) -> torch.Tensor:
        act_emb = self.action_layers(self.action_input(actions_4))
        hidden = world.trunk(torch.cat((world.state_norm(z), act_emb), dim=1))
        return self.delta(hidden)

    def loss(self, world: OneStepWorld, quad_batch: torch.Tensor) -> torch.Tensor:
        d = self.state_dim
        z, actions_4, endpoint = quad_batch.detach().split((d, self.horizon_actions_dim, d), dim=1)
        target = endpoint - z
        return F.mse_loss(self(world, z, actions_4), target) / target.square().mean().clamp_min(1e-4)


class OnlineLearner:
    """Unified SAC / 1-Step MBPO / 1-Step MBPO + 4-Step FDM Aux off-policy learner."""

    RECIPES = ("sac", "mbpo_1step", "mbpo_wm4_aux")

    def __init__(
        self,
        recipe: str = "mbpo_wm4_aux",
        *,
        ssl_action_embedder: ActionChunkEmbedder | None = None,
        state_dim: int = LATENT_DIM,
        hidden_dim: int = 768,
        depth: int = 5,
        trunk_dim: int = 384,
        target_entropy: float = -2.0,
        fdm_aux_weight: float = 1.0,
        imagined_pairs: int = IMAGINED_PAIRS,
        device: torch.device | str = "cpu",
    ):
        if recipe not in self.RECIPES:
            raise ValueError(f"Unknown recipe {recipe!r}; expected one of {self.RECIPES}")
        self.recipe = recipe
        self.state_dim = state_dim
        self.target_entropy = target_entropy
        self.fdm_aux_weight = fdm_aux_weight
        self.imagined_pairs = imagined_pairs
        self.device = torch.device(device)

        self.pi = ResidualActor(state_dim=state_dim, hidden_dim=hidden_dim, depth=depth).to(self.device)
        self.q = EnsembleCritics(state_dim=state_dim, hidden_dim=hidden_dim, depth=depth).to(self.device)
        self.target = copy.deepcopy(self.q).requires_grad_(False).eval()
        self.log_alpha = nn.Parameter(torch.tensor(math.log(0.005), device=self.device))

        is_cuda = self.device.type == "cuda"
        self.qopt = torch.optim.Adam(self.q.parameters(), lr=3e-4, fused=is_cuda)
        self.popt = torch.optim.Adam(self.pi.parameters(), lr=3e-4, fused=is_cuda)
        self.aopt = torch.optim.Adam([self.log_alpha], lr=3e-4, fused=is_cuda)

        self.world: OneStepWorld | None = None
        self.world_opt: torch.optim.Adam | None = None
        if recipe != "sac":
            self.world = OneStepWorld(ssl_action_embedder, state_dim=state_dim, trunk_dim=trunk_dim).to(self.device)
            if recipe == "mbpo_wm4_aux":
                self.world.four = FourStepAuxHead(
                    ssl_action_embedder, state_dim=state_dim, trunk_dim=trunk_dim
                ).to(self.device)
            self.world_opt = torch.optim.Adam(self.world.parameters(), lr=3e-4, fused=is_cuda)

        self.q_clock = 0
        self.pi_clock = 0
        self.world_updates = 0
        self.last_world_losses: dict[str, float] = {}

    @torch.no_grad()
    def observe_real_transitions(self, batch: torch.Tensor) -> None:
        if self.world is None or len(batch) == 0:
            return
        moments = self.world.moments(batch)
        weight = -math.expm1(-len(batch) / CALIBRATION_WINDOW)
        self.world.calibration.lerp_(moments, weight)

    def fit_world_step(self, one_batch: torch.Tensor, four_batch: torch.Tensor | None = None) -> dict[str, float]:
        if self.world is None or self.world_opt is None:
            raise RuntimeError("Pure SAC has no latent world model")
        self.world_opt.zero_grad(set_to_none=True)
        one_loss = self.world.fit_loss(one_batch)
        total = one_loss
        stats = {"one_step": float(one_loss.detach().item())}
        if self.recipe == "mbpo_wm4_aux":
            if four_batch is None:
                raise ValueError("mbpo_wm4_aux requires a 4-step window batch")
            four_loss = self.world.four.loss(self.world, four_batch)
            total = one_loss + self.fdm_aux_weight * four_loss
            stats["four_step_fdm"] = float(four_loss.detach().item())
        total.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.world.parameters(), 5.0)
        if not torch.isfinite(grad_norm):
            raise RuntimeError("Non-finite world-model gradient")
        self.world_opt.step()
        self.world_updates += 1
        stats["grad_norm"] = float(grad_norm.detach().item())
        self.last_world_losses = stats
        return stats

    @torch.no_grad()
    def _augment_with_imagination(self, batch: torch.Tensor) -> torch.Tensor:
        if self.world is None:
            return batch
        pairs = min(self.imagined_pairs, len(batch))
        real = batch[:pairs]
        z = real[:, : self.state_dim]
        sampled_action, _ = self.pi.sample(z)
        next_z, reward, terminal = self.world.predict(z, sampled_action)
        imagined = torch.cat((z, sampled_action, next_z, reward, GAMMA * (1.0 - terminal)), dim=1)
        return torch.cat((real, imagined), dim=0)

    def critic_step(self, real_batch: torch.Tensor, four_batch: torch.Tensor | None = None) -> float:
        if self.world is not None and self.q_clock % FIT_EVERY_Q == 0:
            self.fit_world_step(real_batch, four_batch)
        transition = self._augment_with_imagination(real_batch)
        d = self.state_dim
        z, action, next_z, reward, discount = transition.split((d, 2, d, 1, 1), dim=1)
        with torch.no_grad():
            next_action, log_prob = self.pi.sample(next_z)
            first = torch.randint(self.q.num_heads, (1,), device=z.device)
            second = (first + torch.randint(1, self.q.num_heads, (1,), device=z.device)) % self.q.num_heads
            ids = torch.cat((first, second))
            soft_v = self.target(next_z, next_action, ids).amin(0) - self.log_alpha.exp() * log_prob
            backup = reward + discount * soft_v
        loss = (self.q(z, action) - backup).square().mean()
        self.qopt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        if not torch.isfinite(grad_norm):
            raise RuntimeError("Non-finite Q gradient")
        self.qopt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.q.parameters()), 0.005)
        self.q_clock += 1
        return float(loss.detach().item())

    def actor_step(self, z: torch.Tensor) -> float:
        action, log_prob = self.pi.sample(z)
        self.q.requires_grad_(False)
        try:
            policy_loss = (self.log_alpha.detach().exp() * log_prob - self.q(z, action).mean(0)).mean()
            self.popt.zero_grad(set_to_none=True)
            policy_loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.pi.parameters(), 10.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError("Non-finite policy gradient")
            self.popt.step()
        finally:
            self.q.requires_grad_(True)
        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.aopt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.aopt.step()
        self.pi_clock += 1
        return float(policy_loss.detach().item())

    def state_dict(self) -> dict:
        payload = {
            "recipe": self.recipe,
            "pi": self.pi.state_dict(),
            "q": self.q.state_dict(),
            "target": self.target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "q_clock": self.q_clock,
            "pi_clock": self.pi_clock,
            "world_updates": self.world_updates,
            "last_world_losses": self.last_world_losses,
        }
        if self.world is not None:
            payload["world"] = self.world.state_dict()
        return payload
