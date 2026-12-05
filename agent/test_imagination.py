"""CPU regressions for the additional imagination policy recipes."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from . import imagination, ppo, replay
from .policy import ContinuousActor, make_heads
from .policy_updates import pmpo_update, sign_weights
from .rollout import collect, panel


class Teacher(nn.Module):
    def agent_context(self, z):
        return [(z, z)], z[:, :1].expand(-1, 512)


class Student(nn.Module):
    def generate(self, kv, action, noise):
        return kv[0][0] + .01 + .005 * action[:, :1] + .002 * noise.tanh()


class Coverage(nn.Module):
    def forward(self, h):
        return h[:, :1].clamp(.001, .999).logit()


class ImaginationTest(unittest.TestCase):
    device = torch.device("cpu")

    def setUp(self):
        self.prior_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.prior_threads)
        self.bc = ContinuousActor().state_dict()
        self.wm = (Teacher(), Student(), Coverage())
        z = torch.linspace(.1, .25, 8)[:, None]
        indices = np.arange(len(z))
        self.roots = (z, torch.full((len(z),), 300), indices, indices, z.flatten())

    def test_horizons_and_stream_order(self):
        for variant, horizon in imagination.HORIZONS.items():
            args = SimpleNamespace(mode="train", variant=variant, rollout_devices=1, budget=None)
            config = imagination.configure(args)
            self.assertEqual(config["global_rollout_starts"] * horizon, 5_376)
            self.assertEqual(config["value_warmup_steps"], 1_000_000 if variant == "warmup" else 0)
        heads, *_ = make_heads(self.bc, args, self.device, 1, horizon=32, reference_init=True)
        outcome = panel(heads.actor, self.wm, self.roots, replay.VALID_SEED, 0, 1, horizon=32)
        self.assertTrue((outcome[:, 3] == 32).all())
        torch.testing.assert_close(heads.value_features(torch.zeros(2, 513), torch.tensor([32, 8]))[:, -1],
                                   torch.tensor([1., .25]))

        def streams():
            return [ppo.rngs(self.device, args.seed, rank) for rank in range(8)]

        generators = streams()
        whole = imagination.collect_parts(heads.distribution, heads.value, self.wm, self.roots,
                                          generators, 32, 17, True, 21)
        generators = streams()
        primary = imagination.collect_parts(heads.distribution, heads.value, self.wm, self.roots,
                                            generators[:4], 32, 17, True, 21)
        replica = imagination.collect_parts(heads.distribution, heads.value, self.wm, self.roots,
                                            generators[4:], 32, 17, True, 21, offset=4)
        self.assertEqual([len(rows["h"]) for rows in whole], [3, 2, 2, 2, 2, 2, 2, 2])
        torch.testing.assert_close(whole, primary + replica, rtol=0, atol=0)

    def test_pmpo_uses_rollout_sign_means_and_updates_heads(self):
        for advantage in (torch.tensor([0., -1., 3., -2., -3.]), torch.tensor([0., 1.]), torch.tensor([-1., -2.])):
            logp = torch.arange(len(advantage)).float() - 3.1
            expected = sum(weight * logp[mask].mean() for weight, mask in
                           ((-.5, advantage >= 0), (.5, advantage < 0)) if mask.any())
            torch.testing.assert_close((sign_weights(advantage, .5) * logp).mean(), expected)

        args = SimpleNamespace(mode="profile", variant="pmpo", rollout_devices=1, budget=None)
        imagination.configure(args)
        heads, _, aopt, vopt = make_heads(self.bc, args, self.device, 1)
        _, action, world = ppo.rngs(self.device, args.seed, 0)
        z, remaining, _, _, peak = self.roots
        rows, _ = collect(heads.distribution, heads.value, self.wm, z, remaining, peak, 8,
                          policy_rng=action, world_rng=world)
        rows["advantage"] -= rows["advantage"].median()
        stats = pmpo_update(heads, aopt, vopt, rows, epochs=1, minibatch=23, seed=4, bc_kl=.3, alpha=.5)
        self.assertEqual(stats["optimizer_steps"], 3)
        self.assertGreater(stats["positive_count"], 0)
        self.assertGreater(stats["negative_count"], 0)
        self.assertGreater(stats["exact_kl"], 0)
        self.assertGreater(stats["value_grad_norm"], 0)
        self.assertTrue(all(param.grad is None for param in heads.scale_reference.parameters()))
        self.assertTrue(aopt.state and vopt.state)

    def test_policy_variants_resume_exactly(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("joint", "student", "rows", "frames", *replay.LABEL_FILES):
                (root / name).write_text(name)

            def train(out, variant, resume=None):
                args = SimpleNamespace(mode="profile", variant=variant, rollout_devices=1, budget=None,
                                       out=out, resume=resume, labels=root, fm=root / "fm", selection=root / "selection",
                                       **{name: root / name for name in ("joint", "student", "rows", "frames")})
                with patch.object(imagination, "load_inputs", return_value=(self.wm, self.bc, 1250)), \
                        patch.object(replay, "load", return_value={0: self.roots, 1: self.roots}), \
                        redirect_stdout(io.StringIO()):
                    imagination.run(args, imagination.configure(args), self.device, None)
                return torch.load(out / "latest.pt", weights_only=True, map_location=self.device)

            for variant in ("warmup", "h8_ema", "pmpo"):
                with self.subTest(variant=variant):
                    out = root / variant
                    whole = train(out, variant)
                    boundary = out / "recovery_0000064.pt"
                    first = torch.load(boundary, weights_only=True, map_location=self.device)
                    if variant == "warmup":
                        torch.testing.assert_close(first["actor"], make_heads(
                            self.bc, SimpleNamespace(seed=125011, fixed_bc_scale=.5, lr=1e-5, value_lr=1e-4),
                            self.device, 1)[0].actor.state_dict(), rtol=0, atol=0)
                        self.assertEqual(first["actor_opt"]["state"], {})
                        self.assertTrue(whole["actor_opt"]["state"])
                        log = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
                        self.assertEqual([row["actor_effective_steps"] for row in log], [0, 64])
                        self.assertEqual([row["critic_warmup"] for row in log], [True, False])
                    elif variant == "h8_ema":
                        self.assertTrue(any(not torch.equal(param, whole["value"][name])
                                            for name, param in whole["value_ema"].items()))
                    resumed_dir = root / f"{variant}-resumed"
                    resumed = train(resumed_dir, variant, boundary)
                    self.assertEqual(whole["config"], resumed["config"])
                    for key in whole.keys() - {"wall_s", "config"}:
                        torch.testing.assert_close(whole[key], resumed[key], rtol=0, atol=0)
                    self.assertEqual([len(streams) for streams in resumed["worker_rng"]], [3] * 8)
                    with np.load(out / "validation_0000128.npz") as expected, \
                            np.load(resumed_dir / "validation_0000128.npz") as observed:
                        np.testing.assert_array_equal(expected["policy"], observed["policy"])
