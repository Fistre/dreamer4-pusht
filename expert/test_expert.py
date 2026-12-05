"""CPU unit tests for the zero-demonstration online H-JEPA + SAC / MBPO expert package."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from data.prepare_episodes import read_export, read_json
from expert.jepa import (
    CLSEncoder,
    Geometry,
    JEPABackbone,
    SIGReg,
    ViTBackbone,
    jepa_optimizer,
)
from expert.replay import EncoderPublisher, OnlineReplay, export_episodes, running_peak_reward
from expert.rl import OnlineLearner


def _tiny_jepa(image_side: int = 56, latent_dim: int = 32) -> JEPABackbone:
    vit = ViTBackbone(image_size=image_side, patch_size=14, embed_dim=48, depth=2, num_heads=4)
    enc = CLSEncoder(vit, native_dim=48, proj_dim=latent_dim, image_side=image_side)
    return JEPABackbone(
        enc,
        latent_dim=latent_dim,
        predictor_depth=2,
        predictor_heads=4,
        sigreg_knots=9,
        sigreg_proj=64,
    )


def test_jepa_losses_and_bn_freeze():
    torch.manual_seed(7)
    model = _tiny_jepa(image_side=56, latent_dim=32)
    opt = jepa_optimizer(model)
    bn = model.encoder.project.net[1]
    before_batches = int(bn.num_batches_tracked.item())

    images = torch.randint(0, 256, (4, 4, 56, 56, 3), dtype=torch.uint8)
    actions = torch.empty(4, 3, 4, 2).uniform_(-1.0, 1.0)
    adjacent = torch.randint(0, 256, (4, 56, 56, 3), dtype=torch.uint8)

    fdm, sigreg, idm = model.losses(images, actions, adjacent, slot=1)
    assert fdm.ndim == 0 and sigreg.ndim == 0 and idm.ndim == 0
    assert torch.isfinite(fdm) and torch.isfinite(sigreg) and torch.isfinite(idm)
    # 1 batch flatten + 4 per-step projections = 5 tracked BN updates; adjacent IDM pass must NOT increment BN
    assert int(bn.num_batches_tracked.item()) - before_batches == 4

    opt.zero_grad(set_to_none=True)
    (fdm + idm + 0.09 * sigreg).backward()
    opt.step()
    assert all(p.isfinite().all() for p in model.parameters())


def test_sigreg_and_d4_geometry():
    torch.manual_seed(11)
    reg = SIGReg(knots=9, num_proj=128)
    gaussian = torch.randn(3, 64, 16)
    collapsed = torch.zeros(3, 64, 16)
    assert reg(collapsed) > reg(gaussian)

    geom = Geometry("cpu", side=28)
    rgb = torch.randint(0, 256, (2, 3, 28, 28, 3), dtype=torch.uint8)
    xy = torch.tensor([[[0.5, -0.25], [-0.8, 0.4]], [[0.1, 0.9], [-0.3, -0.7]]], dtype=torch.float32)
    zero_shift = torch.zeros((2, 2), dtype=torch.long)

    # Four 90-degree rotations equal identity on both images and relative actions
    cur_rgb, cur_xy = rgb.clone(), xy.clone()
    rot90 = torch.ones((2,), dtype=torch.long)
    for _ in range(4):
        cur_rgb = geom.images(cur_rgb, rot90, zero_shift)
        cur_xy = geom.relative_actions(cur_xy, rot90)
    assert torch.equal(cur_rgb, rgb)
    assert torch.allclose(cur_xy, xy, atol=1e-6)


def test_sac_mbpo_and_four_step_trunk_gradient():
    torch.manual_seed(19)
    d = 32
    jepa = _tiny_jepa(image_side=56, latent_dim=d)
    for recipe in ("sac", "mbpo_1step", "mbpo_wm4_aux"):
        learner = OnlineLearner(
            recipe=recipe,
            ssl_action_embedder=jepa.action,
            state_dim=d,
            hidden_dim=64,
            depth=2,
            trunk_dim=48,
            imagined_pairs=8,
            device="cpu",
        )
        z = torch.randn(16, d)
        act = torch.empty(16, 2).uniform_(-1.0, 1.0)
        nz = z + 0.1 * torch.randn(16, d)
        rew = torch.empty(16, 1).uniform_(-0.001, 0.2)
        disc = torch.full((16, 1), 0.99)
        disc[0, 0] = 0.0
        one_batch = torch.cat((z, act, nz, rew, disc), dim=1)
        four_batch = torch.cat((z, torch.empty(16, 8).uniform_(-1.0, 1.0), nz), dim=1)

        learner.observe_real_transitions(one_batch)
        q_loss = learner.critic_step(one_batch, four_batch if recipe == "mbpo_wm4_aux" else None)
        pi_loss = learner.actor_step(z)
        assert np.isfinite(q_loss) and np.isfinite(pi_loss)

        if recipe == "mbpo_wm4_aux":
            # After the initial world-model step moves zero-initialized delta weights off zero,
            # 4-step FDM loss sends strictly positive finite gradient into the shared trunk
            # while keeping detached cached CLS inputs gradient-free.
            quad_req = four_batch.clone().requires_grad_(True)
            aux_loss = learner.world.four.loss(learner.world, quad_req)
            trunk_grad, input_grad = torch.autograd.grad(
                aux_loss,
                (learner.world.trunk[0].weight, quad_req),
                allow_unused=True,
            )
            assert input_grad is None
            assert trunk_grad is not None and 0.0 < trunk_grad.norm().item() < float("inf")


def test_publication_and_dreamer4_export_roundtrip(tmp_path: Path):
    torch.manual_seed(23)
    rng = np.random.default_rng(23)
    jepa = _tiny_jepa(image_side=224, latent_dim=32)
    behavior_enc = copy.deepcopy(jepa.encoder).requires_grad_(False).eval()
    replay = OnlineReplay(capacity=64, image_side=224, latent_dim=32, device="cpu")
    publisher = EncoderPublisher(replay, jepa.encoder, behavior_enc, probe_frames=8)

    # Episode 1: winning trajectory in 14 steps (enough for 12-step SSL and 4-step FDM windows)
    reset_rgb = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    replay.start_episode(0, 31000000, reset_rgb, 0.12)
    peak = 0.12
    for step in range(14):
        win = step == 13
        cov = 0.962 if win else 0.12 + 0.04 * (step + 1)
        rew, peak, term = running_peak_reward(cov, peak)
        assert term is win
        frame = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        act = rng.uniform(-0.9, 0.9, size=(2,)).astype(np.float32)
        replay.add_step(0, act, frame, rew, cov, terminated=term, truncated=False)

    # Episode 2: longer winning trajectory on same seed (to verify shortest-win BC selection) + unfinished cut
    replay.start_episode(0, 31000000, reset_rgb, 0.10)
    peak = 0.10
    for step in range(18):
        win = step == 17
        cov = 0.97 if win else 0.10 + 0.03 * (step + 1)
        rew, peak, term = running_peak_reward(cov, peak)
        frame = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        act = rng.uniform(-0.9, 0.9, size=(2,)).astype(np.float32)
        replay.add_step(0, act, frame, rew, cov, terminated=term, truncated=False)

    assert len(replay.valid_window_starts(4)) == (14 - 3) + (18 - 3)
    assert len(replay.valid_window_starts(12)) == (14 - 11) + (18 - 11)

    ev0 = publisher.publish_all(step=32, reason="warm_fit")
    assert ev0["mode"] == "published"
    # Unchanged weights -> 5K check defers, 10K check publishes
    ev1 = publisher.consider(step=5032, interval=5000)
    assert ev1["mode"] == "deferred"
    ev2 = publisher.consider(step=10032, interval=5000)
    assert ev2["mode"] == "published" and ev2["reason"] == "interval_limit"

    export_dir = tmp_path / "export"
    export_json = export_episodes(replay.all_exportable_episodes(), export_dir)
    spec = read_json(export_json)
    rgb_path, episodes, actions, coverage, kind = read_export(export_json, spec)
    assert rgb_path == (export_dir / "rgb.npy").resolve()
    assert len(episodes) == 2
    assert episodes[0]["bc"] is True and episodes[1]["bc"] is False
    assert actions.shape == (32, 2)
    assert coverage.shape == (34,) and kind.shape == (34,)
