import numpy as np
import torch

from cql.prepare import train_rows
from cql.train import cql_gap


def test_peak_gain_inherits_reset_and_masks_censored_success():
    rows = dict(split=np.zeros(3), episode=np.zeros(3), tick=np.arange(3),
                obs=np.arange(3), nxt=np.arange(1,4), terminal=np.array([0,0,1],bool),
                truncated=np.zeros(3,bool), collection_cut=np.zeros(3,bool),
                coverage=np.array([.4,.2,.7,.95]), coverage_kind=np.array([1,1,1,2]))
    _,_,ids,gains = train_rows(rows,None,"")
    np.testing.assert_array_equal(ids,[0,1])
    np.testing.assert_allclose(gains,[0.,.3])


def test_conservative_gap_uses_behavior_action_as_reference():
    q = torch.tensor([[[.2,.3,.4]],[[.7,.1,-.1]]], requires_grad=True)
    log_density = torch.tensor([[-.1,.2]])
    result = cql_gap(q,log_density,1)
    expected = (q[...,1:] - log_density).exp().sum(-1).log() - q[...,0]
    torch.testing.assert_close(result,expected)
    result.sum().backward()
    torch.testing.assert_close(q.grad[...,0],-torch.ones_like(q[...,0]))
