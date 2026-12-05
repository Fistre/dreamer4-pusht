"""Targeted checks for causal peak features and official episode accounting."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from . import evaluate


class RealEvaluationTest(unittest.TestCase):
    def test_action_trace_replays_decisions_and_marks_only_last_frame(self):
        traces={12:dict(true=[.1,.2],predicted=[.12,.18],relative_actions=[[.25,-.5]]),
                13:dict(true=[0.,.3,.45],predicted=[.01,.2,.44],relative_actions=[[-.5,0.],[.75,1.]])}
        rows=[dict(seed=k,coverage_frames=len(v["true"])) for k,v in traces.items()]
        with TemporaryDirectory() as tmp:
            path=evaluate.write_traces(Path(tmp)/"fixed.json",rows,traces)
            with np.load(path) as archive:
                for i,seed in enumerate(archive["seed"]):
                    start,end=archive["offsets"][i:i+2]
                    np.testing.assert_array_equal(archive["relative_actions"][start:end-1],traces[seed]["relative_actions"])
                    self.assertTrue(np.isnan(archive["relative_actions"][end-1]).all())

    def test_peak_is_causal_and_follows_seed(self):
        inputs = []

        def encode(images):
            return torch.zeros(len(images), 512), torch.as_tensor(images, dtype=torch.float32)

        def actor(features):
            inputs.append(features[:, -1].clone())
            mu = features[:, -1:].expand(-1, 2)
            return mu, torch.zeros_like(mu)

        policy = evaluate.make_policy(encode, actor, with_peak=True)
        policy([.6, .1], [31, 32], [0, 0])
        policy([.2, .4], [32, 31], [1, 1])
        action, estimate = policy([.3], [32], [2])
        policy([.1], [32], [0])
        for actual, expected in zip(inputs, [[.6, .1], [.2, .6], [.3], [.1]], strict=True):
            torch.testing.assert_close(actual, torch.tensor(expected))
        np.testing.assert_allclose(action, [[np.tanh(.3)] * 2])
        np.testing.assert_allclose(estimate, [.3])

    def test_true_reward_is_independent_of_predictions(self):
        class Env:
            class StandardEnv:
                def reset(self, seed):
                    self.seed, self.step_number = seed, 0
                    return np.asarray([0], dtype=np.uint8), {"coverage": .40 if seed == 11 else .98}

                def step(self, _action):
                    self.step_number += 1
                    actual = ([.60, .95, .50, .96] if self.seed == 11 else [.50, .40, .59, .59])
                    coverage = actual[self.step_number - 1]
                    success = coverage > .95
                    return (np.asarray([self.step_number], dtype=np.uint8), min(1., coverage / .95),
                            success, self.step_number == 4, {"coverage": coverage, "is_success": success})

                def close(self):
                    pass

        def policy(batch, seeds, ticks):
            return np.zeros((len(batch), 2)), np.full(len(batch), .97)

        def final(batch):
            return np.asarray([.80, .99])

        with patch.object(evaluate, "HORIZON", 4):
            rows, traces = evaluate.live_group(policy, final, Env, 11, 2)
        win, timeout = rows
        self.assertEqual((win["first95_step"], win["steps"]), (4, 4))
        self.assertTrue(win["win"])
        self.assertTrue(win["truncated"])
        self.assertFalse(timeout["win"])
        self.assertTrue(timeout["truncated"])
        self.assertAlmostEqual(win["true_peak_gain"], .56)
        self.assertEqual(timeout["true_peak_gain"], 0.)
        self.assertEqual(win["predicted_peak_gain"], 0.)
        self.assertAlmostEqual(timeout["predicted_peak_gain"], .02)
        self.assertAlmostEqual(win["official_return"], .60 / .95 + 1. + .50 / .95 + 1.)
        self.assertEqual(win["coverage_frames"], 5)
        self.assertEqual(win["false_positive95_frames"], 3)
        self.assertEqual(win["false_negative95_frames"], 1)
        self.assertEqual(traces[11]["true"], [.40, .60, .95, .50, .96])
        self.assertEqual(traces[11]["predicted"], [.97, .97, .97, .97, .80])


if __name__ == "__main__":
    unittest.main()
