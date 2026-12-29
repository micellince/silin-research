"""Likelihood updates from duplicated and correlated numerical observations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "49"))
try:
    from cubes49 import CELLS as CELLS
    from cubes49 import Adam, initialization, loss_grad, softmax
    from cubes49 import np as np
    from cubes49 import rng as rng
    from run49 import choose as choose
    from run49 import neighbors, rules
    from run49 import response as response
finally:
    sys.path.pop(0)

COUNTS = np.array([1, 3, 9, 27, 81, 729], np.int64)
GROUPS = ("copies", "sources", "mean", "limit", "shared")
RATE = np.log(18.0)
STEP = 0.005
PULSE = 0.03
SEEDS = tuple(range(5001, 5033))
BLOCKS = 24
TRAIN = 512
N = np.arange(2)
TAGS = ("independent", "coherent")


def cases(seed):
    return rules(seed, "field")


def mixture(logit, q):
    # log((p(B)*P(data|B)+p(A)*P(data|A))/(... swapped ...)), reduced to an odds transform.
    a = np.log1p(-q)
    b = np.log(q)
    return np.logaddexp(a + logit, b) - np.logaddexp(a, b + logit)


class Credence:
    """No hidden task identity, time index, desired output or feedback labels."""

    def __init__(self):
        self.odds = np.zeros((len(GROUPS), len(COUNTS)))
        self.pending = None

    def predict(self):
        if self.pending is not None:
            raise RuntimeError("Previous result pending")
        self.pending = self.odds > 0
        return self.pending.astype(np.int8)

    def update(self, evidence):
        if self.pending is None:
            raise RuntimeError("No prediction")
        # The first m distinct IDs are repeated 729/m times. All copies agree exactly.
        sums = RATE * np.cumsum(evidence, dtype=np.int64)[COUNTS - 1]
        signals = np.stack(
            [
                sums * (CELLS // COUNTS),
                sums,
                sums / COUNTS,
                np.clip(sums, -RATE, RATE),
                mixture(sums, PULSE),
            ]
        )
        self.odds = mixture(self.odds + signals, STEP)
        self.pending = None


class Pair:
    def __init__(self, seed):
        # Two experiences start from identical weights. Neither sees the true hidden class.
        enc, dec, _ = initialization(seed)
        self.enc = Adam(np.stack([enc, enc]))
        self.dec = Adam(np.stack([dec, dec]))

    def train(self, seed, steps=TRAIN):
        w, p = cases(seed)
        g = rng(seed, 54)
        state = g.integers(3, size=(2, CELLS))
        final = np.zeros(2, np.int64)
        for tick in range(steps):
            x = neighbors(state)
            action = g.integers(3, size=2)
            logits = x @ self.enc.w
            d = self.dec.w[N, action]
            forecasts = d.argmax(-1)[N[:, None], logits.argmax(-1)]
            clean = np.stack([response(x[i], action[i], p[i], w[i])[1] for i in N])
            state = np.where(g.random(clean.shape) < 0.15, g.integers(3, size=clean.shape), clean)
            if tick >= steps - 64:
                final += (forecasts == state).sum(1)
            de, dd = loss_grad(x, softmax(logits), d, state)
            grad = np.zeros_like(self.dec.w)
            grad[N, action] = dd
            self.enc.update(de)
            self.dec.update(grad)
        assert self.enc.step == self.dec.step == steps
        return final

    def forecast(self, x):
        z = (x @ self.enc.w).argmax(-1)
        d = self.dec.w.argmax(-1)
        return d[N[:, None, None], np.arange(3)[None, :, None], z[:, None, :]]
