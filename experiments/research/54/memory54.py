"""Structured uncertainty. The same world predictions feed several possible history decoders."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "53"))
try:
    from connect53 import Forecast, normalize
    from world53 import CELLS as CELLS
    from world53 import CHANNELS, EYE, PERMS, Future, np
    from world53 import World as World
finally:
    sys.path.pop(0)

MATRIX = EYE[PERMS].reshape(6, 9)
SIZE = CHANNELS * 6
NAMES = ("flat", "pause", "keep")


class Phys:
    """Only the two separated predictors in 53. No access to the extra scalar."""

    def __init__(self, seed, first):
        initial = Forecast(seed, first)
        self.model = m = Future(seed, ("balance", "balance"))
        m.w.w[:] = initial.w.w[2:]
        m.d.w[:] = initial.d.w[2:]
        m.teacher[:] = initial.teacher[2:]
        self.mask = initial.mask[2:].copy()
        self.quality = np.zeros((2, CHANNELS))
        self.links = np.ones((2, 3, CHANNELS, 3))
        self.steps = 0
        self.pending = None

    def predict(self, current):
        if self.pending is not None:
            raise RuntimeError("result pending")
        _, z, _ = self.model.predict(current)
        self.pending = (z, normalize(self.links), self.quality.argmax(0))

    def sensor(self, positions):
        z, q, ids = self.pending
        # [locations, action, sensor, value]
        code = z[ids][:, :, positions].transpose(2, 1, 0)
        return q[ids, code, np.arange(CHANNELS)]

    def commit(self, planned, executed):
        self.model.commit(planned, executed)
        z, q, _ = self.pending
        self.pending = (z[:, executed], q)

    def observe(self, y):
        z, q = self.pending
        self.pending = None
        m = self.model
        m.receive(y, None)
        m.w.w *= self.mask
        m.teacher *= self.mask
        m.w.m *= self.mask
        m.w.v *= self.mask
        counts = (EYE[z].transpose(0, 2, 1) @ EYE[y].reshape(len(y), -1)).reshape(2, 3, CHANNELS, 3)
        good = np.take_along_axis(counts, q.argmax(-1, keepdims=True), -1).sum((1, 3))
        self.quality = 0.95 * self.quality + 0.05 * good / len(y)
        self.links = 0.98 * self.links + counts
        self.steps += 1


class Beliefs:
    def __init__(self, n):
        self.flat = np.full((n, SIZE), 0.9 / SIZE)
        self.unknown = np.full((n, 1), 0.1)
        self.active = self.flat.copy()
        self.idle = np.full((n, SIZE), 0.1 / SIZE)
        self.steps = np.zeros(n, int)

    def repeat(self, n):
        b = Beliefs(0)
        for k, x in vars(self).items():
            setattr(b, k, np.concatenate([x] * n))
        return b

    def forecast(self, options):
        # [location, action, sensor, value] -> [decoder, individual, location, action, value]
        u = np.stack((self.flat, self.active, self.active + self.idle))
        maps = (u.reshape(*u.shape[:2], CHANNELS, 6) @ MATRIX).reshape(*u.shape[:2], CHANNELS * 3, 3)
        order = options.reshape(-1, CHANNELS * 3)
        p = (order @ maps).reshape(*u.shape[:2], *options.shape[:2], 3)
        weight = u.sum(-1)[:, :, None, None, None]
        return 0.7 * p + 0.1 * weight + (1 - weight) / 3

    def observe(self, new, signal):
        # signal = -1 is a missing slot, not an observed "-" trit.
        use = signal >= 0
        h = signal[use]
        if not len(h):
            return
        likelihood = np.where(PERMS[:, new].T.reshape(1, SIZE) == h[:, None], 0.8, 0.1)
        f = self.flat[use] * likelihood
        missing = self.unknown[use] / 3
        total = f.sum(-1, keepdims=True) + missing
        self.flat[use] = 0.995 * f / total + 0.005 * 0.9 / SIZE
        self.unknown[use] = 0.995 * missing / total + 0.005 * 0.1
        a = self.active[use] * likelihood
        b = self.idle[use] / 3
        norm = (a + b).sum(-1, keepdims=True)
        a /= norm
        b /= norm
        self.active[use] = 0.990 * a + 0.005 * a.mean(-1, keepdims=True) + 0.005 * b
        self.idle[use] = 0.995 * b + 0.005 * a
        self.steps[use] += 1
