import torch

from .model import AgentTeacher
from .phase2 import selection_key, stopping_reason
from .supervision import transform_action


def test_cls_gradient_and_visual_cache():
    torch.manual_seed(2)
    teacher = AgentTeacher(64, 2, 2)
    image = torch.randn(1, 16, 28, 28)
    reference, _ = teacher.context(image)
    cache, cls = teacher.agent_context(image)
    for left, right in zip(reference, cache, strict=True):
        for a, b in zip(left, right, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    loss = cls[:, :3].sum()
    cls_grad, qkv_grad = torch.autograd.grad(loss, (teacher.agent_cls, teacher.layers[0].qkv.weight))
    for grad in (cls_grad, qkv_grad):
        assert torch.isfinite(grad).all()
        assert grad.count_nonzero() > 0


def test_all_window_action_orientations():
    a = torch.tensor([[.3, .6]]).expand(8, -1)
    expected = torch.tensor([[.3, .6], [.6, -.3], [-.3, -.6], [-.6, .3],
                             [-.3, .6], [-.6, -.3], [.3, -.6], [.6, .3]])
    torch.testing.assert_close(transform_action(a, torch.arange(8)), expected)


def test_distinct_validation_selection_rules():
    better_nll = {"action_nll": .1, "coverage_max_pp": 3.}
    better_coverage = {"action_nll": .2, "coverage_max_pp": 2.}
    assert selection_key("warmup", better_nll) < selection_key("warmup", better_coverage)
    assert selection_key("balance", better_nll) > selection_key("balance", better_coverage)
    assert selection_key("augment", better_nll) > selection_key("augment", better_coverage)
    history = [{"step": step, "coverage_max_pp": 10.}
               for step in (0, 250, 500, 750, 1000, 1250)]
    assert stopping_reason("augment", history[:-1], 1000, 2000) is None
    assert stopping_reason("augment", history, 1250, 2000) == "two_validations_without_lower_worst_error"
    history = [{"step": step, "best_nll": 3.} for step in (500, 750, 1000, 1250, 1500)]
    assert stopping_reason("warmup", history, 1500, 20000) == "four_validation_plateau"


def test_compact_rgb_panel_keeps_requested_order(tmp_path):
    import numpy as np

    from .rgb_metrics import read_recorded_rgb

    rgb = np.zeros((3, 224, 224, 3), dtype=np.uint8)
    rgb[:, 0, 0, 0] = [20, 40, 90]
    np.savez(tmp_path / "validation_rgb.npz", frame_id=[2, 4, 9], rgb=rgb)
    result = read_recorded_rgb(tmp_path, np.array([[9, 2], [4, 9]]))
    np.testing.assert_array_equal(result[..., 0, 0, 0], [[90, 20], [40, 90]])
