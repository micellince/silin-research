"""Two local ternary grids, trained on generated snapshots only."""

import itertools
import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
# Set the worker limits above before initializing the math libraries.
import torch as t  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

t.set_num_threads(1)
t.use_deterministic_algorithms(True)
SIDE = 9
N = SIDE**3
OFFSETS = tuple(itertools.product((-1, 0, 1), repeat=3))
DIAGONALS = tuple(itertools.product((-1, 1), repeat=3))
SEEDS = tuple(range(4501, 4517))
STEPS = 480
TASKS = ("move", "sum", "late", "return")
MODES = ("given", "learn")
EVAL = (0, 1, 8, 32, 128, 256, 480)


def offset_table():
    ids = t.arange(N).reshape(SIDE, SIDE, SIDE)
    return t.stack([t.roll(ids, tuple(-x for x in d), (0, 1, 2)).flatten() for d in OFFSETS], 1)


NEAR = offset_table()
assert NEAR.shape == (N, 27)


def rng(seed):
    return t.Generator(device="cpu").manual_seed(seed)


def direction(seed):
    return DIAGONALS[(seed - SEEDS[0]) % 8]


def source(d):
    step = NEAR[:, OFFSETS.index(d)]
    return step[step]


def frames(seed, count):
    g = rng(seed)
    a, b = t.randint(-1, 2, (2, count, N), generator=g).float()
    q = t.randint(0, 2, (count, N), generator=g).float() * 2 - 1
    return a, b, q


def target(a, b, q, src, task):
    u, v = a[:, src], b[:, src]
    if task == "move":
        z = u
    elif task == "sum":
        z = (u + v + 1) % 3 - 1
    elif task in ("late", "return"):
        z = t.where(q > 0, u, v)
    else:
        raise ValueError(task)
    return z.long()


def trits(logits):
    return logits.argmax(-1) - 1


def mlp(width):
    return nn.Sequential(nn.Linear(width, 24), nn.Tanh(), nn.Linear(24, 3))


class Pair(nn.Module):
    """The two networks have separate MLPs. Spatial parameters are shared across cells."""

    def __init__(self, seed, mode, d=None):
        super().__init__()
        assert mode in MODES and ((mode == "given") == (d is not None))
        t.manual_seed(seed)
        self.inner = mlp(3)
        self.outer = mlp(4)
        self.mode = mode
        if mode == "given":
            # This control knows the spatial route, never the requested arithmetic.
            idx = OFFSETS.index(d)
            back = OFFSETS.index(tuple(-x for x in d))
            self.register_buffer("given", F.one_hot(t.tensor([idx, back, idx]), 27).float())
        else:
            # No direction argument, no ordered task ids, no absolute position.
            self.spatial = nn.Parameter(0.05 * t.randn(3, 27))

    def routes(self):
        return self.given if self.mode == "given" else self.spatial.softmax(-1)

    def compress(self, a, b, back, at=None):
        ap, cp, _ = self.routes()
        ids = NEAR if at is None else NEAR[at]

        def read(field, w):
            return field[:, ids] @ w

        v = t.stack((read(a, ap), read(b, ap), read(back, cp)), dim=-1)
        raw = self.inner(v)
        code = trits(raw)
        # A single trit per site. One-hot is a lossless representation of that trit.
        hard = F.one_hot(code + 1, 3).float()
        if t.is_grad_enabled():
            soft = raw.softmax(-1)
            hard = hard + (soft - soft.detach())
        return code, hard

    def read(self, hard, q, at=None):
        gates = self.routes()[2]
        if at is None:
            field = hard[:, NEAR, :]
            switch = q
        else:
            # compress() was restricted to the 27 neighbors of each selected site.
            field = hard
            switch = q[:, at]
        v = (field * gates[:, None]).sum(-2)
        return self.outer(t.cat((v, switch.unsqueeze(-1)), dim=-1))

    def forward(self, a, b, q, back):
        code, hard = self.compress(a, b, back)
        return self.read(hard, q), code


def build(seed, mode):
    return Pair(seed, mode, direction(seed) if mode == "given" else None)


def train(seed, mode, task, steps=STEPS):
    net = build(seed, mode)
    src = source(direction(seed))
    opt = t.optim.Adam(net.parameters(), lr=0.032, foreach=False)
    a, b, q = frames(100000 + seed, steps)
    curve = []
    for i in range(steps):
        x, y, w = a[i : i + 1], b[i : i + 1], q[i : i + 1]
        logits, code = net(x, y, w, w if task == "return" else t.zeros_like(w))
        # The next observation only becomes available after the forward pass.
        expected = target(x, y, w, src, task)
        loss = F.cross_entropy(logits.reshape(-1, 3), expected.flatten() + 1)
        if i + 1 in EVAL or i == 0:
            curve.append((i + 1, int((trits(logits) == expected).sum())))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert all(t.isfinite(v).all() for v in net.parameters())
    return net.eval(), curve
