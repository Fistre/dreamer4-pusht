"""Continuous actors, frozen visual readouts, and PPO head initialization."""
from contextlib import nullcontext
from pathlib import Path
import copy
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .model import AgentTeacher
from world.model import ImageDynamics


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
HORIZON = 8


class ContinuousActor(nn.Module):
    def __init__(self, input_width=512, projection=nn.Linear):
        super().__init__()
        self.trunk = nn.Sequential(projection(input_width, 256), nn.LayerNorm(256), nn.Tanh())
        self.h = nn.ModuleList(nn.Sequential(nn.Linear(width, 768), nn.LayerNorm(768), nn.SiLU())
                               for width in (256, 768, 768, 768, 768))
        self.out = nn.Linear(768, 4)

    def forward(self, x):
        h = self.h[0](self.trunk(x))
        for layer in self.h[1:]:
            h = h + layer(h)
        return self.out(h).chunk(2, -1)


class PeakProjection(nn.Linear):
    def forward(self, features):
        # Retain the checkpoint's two-part projection and the BC matrix multiplication.
        visual = nn.functional.linear(features[:, :512].contiguous(), self.weight[:, :512].contiguous(), self.bias)
        return visual + features[:, 512:] * self.weight[:, 512]


class PeakActor(ContinuousActor):
    def __init__(self):
        super().__init__(input_width=513, projection=PeakProjection)


class Heads(nn.Module):
    def __init__(self, bc, fixed_bc_scale, *, horizon=HORIZON, value_time_scale=None, value_rng=None):
        super().__init__()
        self.value_time_scale = horizon if value_time_scale is None else value_time_scale
        self.actor = PeakActor()
        layers = []
        with torch.random.fork_rng(devices=[]) if value_rng is not None else nullcontext():
            if value_rng is not None:
                torch.set_rng_state(value_rng)
            for width in (513 if value_rng is not None else 514, 512, 512):
                layers.extend((nn.Linear(width, 512), nn.LayerNorm(512), nn.SiLU()))
            self.value_net = nn.Sequential(*layers, nn.Linear(512, 1))
        nn.init.zeros_(self.value_net[-1].weight)
        nn.init.zeros_(self.value_net[-1].bias)
        if value_rng is not None:
            # Insert the running peak between the original visual features and clock.
            first = self.value_net[0]
            first.weight = nn.Parameter(torch.cat((first.weight[:, :512],
                                                   first.weight.new_zeros(512, 1),
                                                   first.weight[:, -1:]), dim=1))
            first.in_features = 514
        nn.init.zeros_(self.value_net[0].weight[:, 512])
        key = "trunk.0.weight"
        self.actor.load_state_dict(dict(bc, **{key: nn.functional.pad(bc[key], (0, 1))}))
        self.scale_reference = copy.deepcopy(self.actor).eval().requires_grad_(False)
        self.log_scale_multiplier = math.log(fixed_bc_scale)

    def value(self, h, remaining):
        features = self.value_features(h, remaining)
        return self.value_net(features).squeeze(-1)

    def value_features(self, h, remaining):
        return torch.cat((h.float(), remaining[:, None].float() / self.value_time_scale), dim=-1)

    def distribution(self, h):
        mu, _ = self.actor(h.float())
        with torch.no_grad():
            _, ref_ls = self.scale_reference(h.float())
            log_std = ref_ls.clamp(LOG_STD_MIN, LOG_STD_MAX) + self.log_scale_multiplier
        return mu, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def forward(self, h, remaining):
        mu, log_std = self.distribution(h)
        return mu, log_std, self.value(h, remaining)


def make_heads(bc, args, device, size, *, horizon=HORIZON, value_time_scale=None, reference_init=False):
    torch.manual_seed(args.seed)
    value_rng = None
    if reference_init and args.seed == 125011:
        # CPU generator snapshot at value initialization in the recorded ablations.
        state = Path(__file__).with_name("value_init_125011.rng").read_bytes()
        value_rng = torch.frombuffer(bytearray(state), dtype=torch.uint8)
    heads = Heads(bc, args.fixed_bc_scale, horizon=horizon, value_time_scale=value_time_scale, value_rng=value_rng).to(device)
    model = DistributedDataParallel(heads, device_ids=[device.index], broadcast_buffers=False,
                                    gradient_as_bucket_view=True) if size > 1 else heads
    return (heads, model, torch.optim.Adam(heads.actor.parameters(), lr=args.lr, fused=device.type == "cuda"),
            torch.optim.Adam(heads.value_net.parameters(), lr=args.value_lr, fused=device.type == "cuda"))


def frozen(module, state, device):
    module.load_state_dict(state)
    return module.to(device).eval().requires_grad_(False)


def agent_context(teacher, latent):
    with torch.autocast(latent.device.type, dtype=torch.bfloat16, enabled=latent.is_cuda):
        kv, h = teacher.agent_context(latent)
    if h.shape != (len(latent), 512):
        raise ValueError(f"Expected [B,512] from Agent CLS, got {tuple(h.shape)}")
    return kv, h.float()


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_policy(checkpoint, device="cpu"):
    """Read a 513-input actor state from a PPO or CQL checkpoint."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    return frozen(PeakActor(), state["actor"], device)


def load_inputs(device, source, student_path, fm_path, selection, student_step=None):
    ck = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    dmd = torch.load(student_path, map_location="cpu", weights_only=True, mmap=True)
    selected_step = json.loads(selection.read_text())["selected_step"]
    exported_digest = dmd.get("inference_teacher_sha256")
    if exported_digest is None or fingerprint(fm_path) != exported_digest:
        raise ValueError("The DMD export requires its matching frozen FM teacher")
    if ck["step"] != selected_step or (
        dmd["step"] <= 0 if student_step is None else dmd["step"] != student_step
    ):
        raise ValueError("Unexpected joint teacher or DMD update")
    fm_ck = torch.load(fm_path, map_location="cpu", weights_only=True, mmap=True)
    if fm_ck["step"] != selected_step:
        raise ValueError("Exported FM and Agent step differ")
    fm = fm_ck["model"]
    student = ImageDynamics()
    if set(fm) != set(student.state_dict()) or any(not torch.equal(v, ck["teacher"][k]) for k, v in fm.items()):
        raise ValueError("DMD source disagrees with selected joint teacher")
    return ((frozen(AgentTeacher(), ck["teacher"], device),
             frozen(student, dmd["student"], device),
             frozen(nn.Linear(512, 1), ck["coverage"], device)), ck["actor"], selected_step)
