"""Self-supervised H-JEPA (LeWorldModel + IDM + SIGReg) visual representation backbone.

Combines:
- DINOv2-S/14 (or same-architecture random-init ViT-S/14 for scratch ablations)
- 3-history stride-4 causal ARPredictor forward dynamics (FDM)
- Sketch Isotropic Gaussian Regularizer (SIGReg, weight 0.09) to prevent collapse
- Adjacent-frame Inverse Dynamics Modeling (IDM) to prevent slow-feature collapse
- Equivariant D4 dihedral + +/-4 px XY shift online views (35% canonical retention)
"""
from __future__ import annotations

import math
from pathlib import Path

from einops import rearrange
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


IMAGE_SIDE = 224
HISTORY = 3
ACTION_STRIDE = 4
LATENT_DIM = 256
SIGREG_WEIGHT = 0.09
CANONICAL_FRACTION = 0.35


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer (Epps-Pulley characteristic-function test).

    Adapted from Lucas Maes' LeWorldModel implementation (MIT License, see LICENSE.lewm).
    """

    def __init__(self, knots: int = 17, num_proj: int = 1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
        dt = 3.0 / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """Compute isotropic Gaussian discrepancy over shape (T, B, D)."""
        directions = torch.randn(proj.size(-1), self.num_proj, device=proj.device, dtype=proj.dtype)
        directions = directions / directions.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)
        x_t = (proj @ directions).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class ProjectionMLP(nn.Module):
    """Two-layer projector with middle BatchNorm1d / LayerNorm normalization."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, norm_fn=nn.BatchNorm1d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActionChunkEmbedder(nn.Module):
    """Conv1d + LayerNorm action-chunk embedder used by the multi-step SSL predictor."""

    def __init__(self, input_dim: int = 2 * ACTION_STRIDE, emb_dim: int = LATENT_DIM, hidden_dim: int = 384):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, hidden_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, input_dim)
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        return self.embed(x)


class CausalAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 16, dim_head: int = 64, dropout: float = 0.1, max_seq_len: int = 16):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
        self.register_buffer("mask", torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        qkv = self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        dots = dots.masked_fill(~self.mask[:seq_len, :seq_len], float("-inf"))
        attn = self.dropout(self.attend(dots))
        out = rearrange(torch.matmul(attn, v), "b h n d -> b n (h d)")
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AdaLNBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float, max_seq_len: int):
        super().__init__()
        self.attn = CausalAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout, max_seq_len=max_seq_len)
        self.ff = FeedForward(dim, mlp_dim, dropout=dropout)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(x, shift_msa, scale_msa))
        x = x + gate_mlp * self.ff(modulate(x, shift_mlp, scale_mlp))
        return x


class ARPredictor(nn.Module):
    """Action-conditioned causal Transformer predictor in CLS latent space."""

    def __init__(
        self,
        num_frames: int = HISTORY,
        depth: int = 6,
        heads: int = 16,
        mlp_dim: int = 2048,
        input_dim: int = LATENT_DIM,
        hidden_dim: int = LATENT_DIM,
        dim_head: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, hidden_dim) * 0.02)
        self.input_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        self.output_proj = nn.Linear(hidden_dim, input_dim) if input_dim != hidden_dim else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            AdaLNBlock(hidden_dim, heads, dim_head, mlp_dim, dropout, max_seq_len=num_frames)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, z: torch.Tensor, action_emb: torch.Tensor) -> torch.Tensor:
        seq_len = z.shape[1]
        x = self.dropout(self.input_proj(z) + self.pos_embedding[:, :seq_len])
        for block in self.layers:
            x = block(x, action_emb)
        return self.output_proj(self.norm(x))


class ViTBackbone(nn.Module):
    """Minimal self-contained ViT-S/14 backbone compatible with random-init scratch or DINOv2."""

    def __init__(
        self,
        image_size: int = IMAGE_SIDE,
        patch_size: int = 14,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size {image_size} must be divisible by patch_size {patch_size}")
        num_patches = (image_size // patch_size) ** 2
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        seq = torch.cat((cls, tokens), dim=1) + self.pos_embed
        out = self.norm(self.blocks(seq))
        return {"x_norm_clstoken": out[:, 0]}


def build_vit_backbone(
    mode: str = "dinov2",
    weights_path: str | Path | None = None,
    *,
    image_size: int = IMAGE_SIDE,
    patch_size: int = 14,
    embed_dim: int = 384,
    depth: int = 12,
    num_heads: int = 6,
) -> tuple[nn.Module, int]:
    """Build either pretrained DINOv2-S/14 or a random-initialized ViT-S/14 backbone."""
    if mode == "scratch":
        return ViTBackbone(image_size, patch_size, embed_dim, depth, num_heads), embed_dim
    if mode != "dinov2":
        raise ValueError(f"Unsupported backbone mode: {mode!r} (expected 'dinov2' or 'scratch')")
    vit = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=(weights_path is None))
    if weights_path is not None:
        state = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
        vit.load_state_dict(state)
    return vit, 384


class CLSEncoder(nn.Module):
    """Maps uint8 [B, H, W, 3] RGB observations to 256-D projected CLS embeddings."""

    def __init__(self, vit: nn.Module, native_dim: int = 384, proj_dim: int = LATENT_DIM, image_side: int = IMAGE_SIDE):
        super().__init__()
        self.vit = vit
        self.native_dim = native_dim
        self.proj_dim = proj_dim
        self.image_side = image_side
        self.project = ProjectionMLP(native_dim, 2048, proj_dim, nn.BatchNorm1d)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[None, :, None, None])

    def tokens(self, images: torch.Tensor) -> torch.Tensor:
        x = (images.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std
        with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda):
            return self.vit.forward_features(x)["x_norm_clstoken"].float()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.project(self.tokens(images))


class JEPABackbone(nn.Module):
    """Single-level H-JEPA (LeWorldModel + IDM + SIGReg) visual representation learner."""

    def __init__(
        self,
        encoder: CLSEncoder,
        *,
        action_dim: int = 2,
        history: int = HISTORY,
        stride: int = ACTION_STRIDE,
        latent_dim: int = LATENT_DIM,
        predictor_depth: int = 6,
        predictor_heads: int = 16,
        sigreg_knots: int = 17,
        sigreg_proj: int = 1024,
    ):
        super().__init__()
        self.encoder = encoder
        self.history = history
        self.stride = stride
        self.latent_dim = latent_dim
        self.action = ActionChunkEmbedder(action_dim * stride, emb_dim=latent_dim)
        self.predictor = ARPredictor(
            num_frames=history,
            depth=predictor_depth,
            heads=predictor_heads,
            mlp_dim=2048,
            input_dim=latent_dim,
            hidden_dim=latent_dim,
            dropout=0.1,
        )
        self.predict_projection = ProjectionMLP(latent_dim, 2048, latent_dim, nn.BatchNorm1d)
        self.regularizer = SIGReg(knots=sigreg_knots, num_proj=sigreg_proj)
        self.inverse_head = nn.Sequential(
            nn.Linear(2 * latent_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, action_dim),
        )

    def encode_sequence(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, T, H, W, 3) uint8
        bsz, steps = images.shape[:2]
        tokens = self.encoder.tokens(images.flatten(0, 1)).reshape(bsz, steps, -1)
        return torch.stack([self.encoder.project(x) for x in tokens.unbind(1)], dim=1)

    def predict(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        # z: (B, history, D), actions: (B, history, stride, 2)
        hidden = self.predictor(z, self.action(actions.flatten(2)))
        return torch.stack([self.predict_projection(x) for x in hidden.unbind(1)], dim=1)

    def inverse_action(self, cur: torch.Tensor, succ: torch.Tensor) -> torch.Tensor:
        delta = F.layer_norm(succ - cur, (self.latent_dim,), eps=1e-4)
        return self.inverse_head(torch.cat((cur, delta), dim=-1))

    def losses(
        self,
        images: torch.Tensor,
        actions: torch.Tensor,
        adjacent: torch.Tensor,
        slot: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (fdm_mse, sigreg_stat, idm_mse) on a stride-4 window plus 1-step adjacent frame."""
        z = self.encode_sequence(images)
        pred = self.predict(z[:, :-1], actions)
        fdm = (pred - z[:, 1:]).square().mean()
        sigreg = self.regularizer(z.transpose(0, 1).float())
        bn = self.encoder.project.net[1]
        was_tracking = bn.track_running_stats
        try:
            bn.track_running_stats = False
            succ = self.encoder(adjacent)
        finally:
            bn.track_running_stats = was_tracking
        idm = (self.inverse_action(z[:, slot], succ) - actions[:, slot, 0]).square().mean()
        return fdm, sigreg, idm


def jepa_optimizer(model: JEPABackbone, backbone_lr: float = 1e-5, heads_lr: float = 5e-5) -> torch.optim.AdamW:
    trunk = list(model.encoder.vit.parameters())
    trunk_ids = {id(p) for p in trunk}
    other = [p for p in model.parameters() if id(p) not in trunk_ids]
    is_cuda = next(model.parameters()).is_cuda
    return torch.optim.AdamW(
        [
            {"params": trunk, "lr": backbone_lr},
            {"params": other, "lr": heads_lr},
        ],
        weight_decay=1e-3,
        fused=is_cuda,
    )


def sample_ssl_views(count: int, update: int, seed: int = 125011) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([seed, 8391, update])
    groups = rng.integers(8, size=count)
    shifts = rng.integers(-4, 5, size=(count, 2))
    canonical = rng.random(count) < CANONICAL_FRACTION
    groups[canonical] = 0
    shifts[canonical] = 0
    return groups, shifts


class Geometry:
    """Joint D4 dihedral rotation/reflection + replicate-padded XY shift for RGB and relative actions."""

    def __init__(self, device: torch.device | str, side: int = IMAGE_SIDE):
        self.side = side
        grid = torch.arange(side * side, device=device).reshape(side, side)
        rotated = [grid.rot90(i, (0, 1)) for i in range(4)]
        self.grids = torch.stack(rotated + [g.flip((1,)) for g in rotated])
        self.axis = torch.arange(side, device=device)
        matrices = torch.tensor(
            [
                [[1.0, 0.0], [0.0, 1.0]],
                [[0.0, 1.0], [-1.0, 0.0]],
                [[-1.0, 0.0], [0.0, -1.0]],
                [[0.0, -1.0], [1.0, 0.0]],
            ],
            dtype=torch.float32,
            device=device,
        )
        mirror = matrices.clone()
        mirror[:, 0] *= -1.0
        self.actions = torch.cat((matrices, mirror), dim=0)

    def images(self, rgb: torch.Tensor, groups: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
        bsz = len(rgb)
        side = self.side
        window = rgb.reshape(bsz, -1, side * side, 3)
        yy = (self.axis[None, :, None] + shifts[:, 1, None, None]).clamp(0, side - 1)
        xx = (self.axis[None, None, :] + shifts[:, 0, None, None]).clamp(0, side - 1)
        index = self.grids[groups[:, None, None], yy, xx].reshape(bsz, 1, side * side, 1)
        return window.gather(2, index.expand_as(window)).reshape_as(rgb)

    def relative_actions(self, xy: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        flat = xy.reshape(len(xy), -1, 2)
        return (flat[:, :, None, :] * self.actions[groups][:, None, :, :]).sum(-1).reshape_as(xy)
