"""CPU checks of the actual joint BC and peak-PPO update plus scripted boundaries."""
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .policy import ContinuousActor, load_policy, make_heads
from .replay import prefix_plan
from .rollout import collect, record_step
from .update import update


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_rollout_update(self):
        c = torch.tensor([.95, .951, .7, .8])
        m = torch.tensor([.8, .99, .8, .75])
        reward, hit, _, live = record_step(c, m, torch.tensor([2,2,2,1]))
        torch.testing.assert_close(reward, torch.tensor([.15,0.,0.,.05]))
        assert hit.tolist() == [False,True,False,False] and live.tolist() == [True,False,True,False]
        archive = dict(obs=np.array([2,0,1,5]), nxt=np.array([3,1,2,6]), episode=np.array([1,1,1,2]),
                       tick=np.array([2,0,1,0]), terminal=np.zeros(4), truncated=np.zeros(4), collection_cut=np.zeros(4))
        groups = prefix_plan(archive,np.array([1,5]),np.array([1,2]))
        assert [g.tolist() for g in groups] == [[0,1],[5]]

        state = {"actor": ContinuousActor().state_dict()}
        args = SimpleNamespace(seed=125011, fixed_bc_scale=.5, lr=1.e-5, value_lr=1.e-4)
        heads, model, aopt, vopt = make_heads(state["actor"], args, torch.device("cpu"), 1)
        original = ContinuousActor()
        original.load_state_dict(state["actor"])
        h = torch.randn(8,512)
        features = torch.cat((h,torch.rand(8,1)), dim=1)
        for observed, expected in zip(heads.actor(features),original(h),strict=True):
            torch.testing.assert_close(observed,expected,rtol=0,atol=0)
        assert heads.actor.trunk[0].weight[:,-1].count_nonzero() == 0
        assert heads.value_net[0].weight[:,512].count_nonzero() == 0

        class Teacher:
            def agent_context(self,z):
                return [(z,z)], z[:,0,None].expand(-1,512)

        class Student:
            def generate(self,kv,action,eps):
                return kv[0][0] + .12

        class Probe:
            def __call__(self,h):
                return h[:,:1].clamp(.001,.999).logit()

        z = torch.tensor([[.1],[.86]])
        rows, result = collect(heads.distribution, heads.value, (Teacher(),Student(),Probe()),
                               z,torch.tensor([3,8]),torch.tensor([.25,.89]),8)
        assert len(rows["h"]) == 4
        torch.testing.assert_close(rows["h"][:,-1],torch.tensor([.25,.89,.25,.34]))
        torch.testing.assert_close(result[:,0],torch.tensor([.21,.09]))
        torch.testing.assert_close(result[:,1],torch.tensor([.46,.98]))
        assert result[:,2:4].tolist() == [[0.,3.],[1.,1.]]
        class FlatStudent:
            def generate(self,kv,action,eps):
                return kv[0][0]

        flat, out = collect(heads.distribution,heads.value,(Teacher(),FlatStudent(),Probe()),
                            z[:1],torch.tensor([300]),torch.tensor([.2]),8)
        assert flat["remaining"].tolist() == list(range(8,0,-1))
        assert out[0,3].item() == 8 and not flat["returns"].count_nonzero()
        metrics = update(model,aopt,vopt,rows, epochs=1,minibatch=4,clip=.2,target_kl=.015,seed=123,bc_kl=.3)
        assert all(np.isfinite(v) for v in metrics.values())
        assert all(p.grad is None for p in heads.scale_reference.parameters())
        assert heads.actor.trunk[0].weight[:,-1].count_nonzero() > 0

        # Verify Window-Boundary Value Bootstrapping + GAE (H=1 TD(0) and H=4 GAE)
        nn_v = heads.value_net[-1]
        torch.nn.init.constant_(nn_v.bias, 0.5)
        h1_rows, h1_out = collect(heads.distribution, heads.value, (Teacher(), Student(), Probe()),
                                  torch.tensor([[.1], [.86]]), torch.tensor([100, 10]),
                                  torch.tensor([.25, .89]), 1, gamma=0.99, gae_lambda=0.95, bootstrap=True)
        assert h1_rows["remaining"].tolist() == [100, 10]
        # Start 0 is live after 1 step (0.22 <= 0.95, left=99 > 0) -> bootstraps V(s_1); Start 1 hits >0.95 -> zero bootstrap
        v0 = heads.value(h1_rows["h"], h1_rows["remaining"])
        boot_h0 = torch.cat((torch.full((1, 512), 0.22), torch.tensor([[0.25]])), dim=1)
        v1_expected = heads.value(boot_h0, torch.tensor([99]))[0].item()
        expected_ret = torch.tensor([0.0 + 0.99 * v1_expected, 0.09])
        torch.testing.assert_close(h1_rows["returns"], expected_ret, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(h1_rows["advantage"], expected_ret - v0, rtol=1e-5, atol=1e-5)
        assert h1_out[:, 3].tolist() == [1.0, 1.0]

    def test_checkpoint_actors(self):
        directory = Path(os.getenv("PUSHT_TEST_CHECKPOINT_DIR", "inputs/artifacts/checkpoints"))
        files = [directory / name for name in ("selected_agent.pt", "ppo25m.pt", "cql.pt")]
        if not all(path.is_file() for path in files):
            self.skipTest("Extract the release checkpoints or set PUSHT_TEST_CHECKPOINT_DIR")
        bc = torch.load(files[0], weights_only=True, mmap=True, map_location="cpu")
        actor = ContinuousActor()
        actor.load_state_dict(bc["actor"])
        h = torch.randn(2, 512)
        peak = torch.cat((h, torch.rand(2, 1)), dim=1)
        with torch.no_grad():
            self.assertEqual(actor(h)[0].shape, (2, 2))
            for checkpoint in files[1:]:
                state = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")["actor"]
                model = load_policy(checkpoint)
                self.assertEqual(model(peak)[0].shape, (2, 2))
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, state[key], rtol=0, atol=0)
