"""Online mixture of predicted next states. A connector updates on receipt of one successor."""

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "47"))
try:
    from learn47 import np as np
    from restart47 import Restart
    from restart47 import challenges as challenges
    from run47 import STEPS as STEPS
    from run47 import rng as rng
    from run47 import simulation as simulation
finally:
    sys.path.pop(0)

SEEDS = tuple(range(4801, 4849))
WORLDS = ("quiet", "local", "repeat", "fresh", "mixed", "bursts")
ARMS = ("long", "prior", "bias", "gate", "direct", "echo")
M = len(ARMS)
LR = 0.08
H = 12
D = 9


@dataclass
class Forecast:
    long: np.ndarray
    short: np.ndarray
    prior: np.ndarray
    base: np.ndarray

    def shared(self):
        # Consume the forecasts from the same prior-driven path.
        return Forecast(
            *(np.broadcast_to(z[1:2], z.shape) for z in (self.long, self.short, self.prior, self.base))
        )


class Sources:
    """Use one independent Restart per condition. Every component sees the same executed step."""

    def __init__(self, start):
        self.n = len(start)
        self.pool = Restart(np.tile(start, (M, 1)))

    def forecast(self):
        pool = self.pool
        prior = pool.estimates()[-pool.n :]
        weight = pool.strength[:, 1:].sum(1)
        norm = pool.strength[:, 1:] / np.where(weight > 0, weight, 1.0)[:, None]
        short = 0.08 + 0.76 * np.einsum("bh,bhkj->bkj", norm, pool.scratch)
        short[weight == 0] = 1 / 3
        return Forecast(
            pool.long.reshape(M, self.n, 9, 3),
            short.reshape(M, self.n, 9, 3),
            prior.reshape(M, self.n, 9, 3),
            weight.reshape(M, self.n),
        )

    def update(self, key, y):
        self.pool.learn(
            np.broadcast_to(key.reshape(-1), (6, key.size)),
            np.broadcast_to(y.reshape(-1), (6, y.size)),
        )


class Gate:
    def __init__(self, seeds):
        self.n = len(seeds)
        self.seed_index = np.arange(self.n)
        self.arm_index = np.arange(M)[:, None]
        self.w = np.broadcast_to(
            np.stack([rng(s, 100).normal(0, 0.3, size=(H, D)) for s in seeds]), (M, self.n, H, D)
        ).copy()
        self.v = np.zeros((M, self.n, H))
        self.b = np.zeros((M, self.n))
        self.trace = np.full((M, self.n, 2, 2), 1 / 3)
        self.updates = 0
        self.pending = None

    def forecast(self, f):
        if self.pending is not None:
            raise RuntimeError("Missing feedback")
        base_log = np.log(np.maximum(f.base, 1e-12) / np.maximum(1 - f.base, 1e-12))
        x = np.empty((M, self.n, D))
        x[..., 0] = f.long.max(-1).mean(-1)
        x[..., 1] = f.short.max(-1).mean(-1)
        x[..., 2] = 0.5 * np.abs(f.long - f.short).sum(-1).mean(-1)
        x[..., 3] = np.clip(base_log / 6, -1, 1)
        x[..., 4:8] = self.trace.reshape(M, self.n, 4)
        x[..., 8] = 1.0
        h = np.tanh(np.einsum("mnhi,mni->mnh", self.w, x))
        shift = self.b + np.einsum("mnh,mnh->mn", self.v, h)
        logit = base_log + shift
        logit[4] = shift[4]
        g = 1 / (1 + np.exp(-logit))
        g[0] = 0
        g[1] = f.base[1]
        g[[2, 3, 5]] = np.where(f.base[[2, 3, 5]] == 0, 0.0, g[[2, 3, 5]])
        p = f.long + g[..., None, None] * (f.short - f.long)
        p[1] = f.prior[1]
        for i in (2, 3, 5):
            neutral = shift[i] == 0
            p[i, neutral] = f.prior[i, neutral]
        self.pending = (f, x, h, g, p)
        return p, g

    def update(self, key, y):
        if self.pending is None:
            raise RuntimeError("No pending step")
        f, x, h, g, p = self.pending
        target = y.copy()
        target[5] = key[5] % 3
        ix = (self.arm_index, self.seed_index, key, target)
        signal = g - g * f.short[ix] / p[ix]
        signal[:2] = 0.0
        # Use output weights from before the current update in the hidden gradient.
        dz = signal[..., None] * self.v * (1 - h * h)
        self.w -= LR * dz[..., None] * x[:, :, None, :]
        self.v[3:] -= LR * signal[3:, :, None] * h[3:]
        self.b -= LR * signal
        idx = (self.arm_index, self.seed_index, key, y)
        actual = np.stack((f.long[idx], f.short[idx]), -1)
        self.trace += (actual[..., None] - self.trace) * np.array([1 / 8, 1 / 128])
        self.pending = None
        self.updates += 1

    def verify(self):
        for z in (self.w, self.v, self.b, self.trace):
            assert np.isfinite(z).all()
        assert not np.any(self.v[:3]) and not np.any(self.b[:2])


def ternary(p, start):
    top = p.argmax(-1)
    base = np.broadcast_to(start, top.shape)
    tied = np.take_along_axis(p, base[..., None], 3)[..., 0] == p.max(3)
    return np.where(tied, base, top)
