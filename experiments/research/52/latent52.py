"""A temporal prediction experiment. Both transmitted grids are ternary."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "49"))
try:
    from cubes49 import CELLS, EYE, NEAR, OFFSETS, PERMS, Adam, np, softmax
finally:
    sys.path.pop(0)

CHANNELS = 12
D = CHANNELS * 3
ARMS = ("frozen", "plain", "sharp", "balance", "even", "wrong", "scramble", "direct")
SHIFT = NEAR[:, OFFSETS.index((1, -1, 1))]
RATE = 0.012
EMA = 0.99


def rng(seed, branch):
    return np.random.default_rng([52, seed, branch])


def encode(raw):
    return EYE[raw].reshape(len(raw), D)


def match_balance(q, steps=3):
    for _ in range(steps):
        q = q / q.sum(1, keepdims=True).clip(min=1e-20)
        q = q / q.sum(-1, keepdims=True).clip(min=1e-20)
    return q


def gradients(inputs, pri, head, target):
    # All categorical paths during training. The closed-loop measurements use hard codes only.
    transitions = softmax(head)
    predicted = (pri @ transitions).clip(min=1e-30)
    mult = target / predicted
    posterior = pri * (mult @ transitions.swapaxes(1, 2))
    delta = pri - posterior
    dw = inputs.T @ delta / len(inputs)
    dh = transitions * (posterior.sum(1)[:, :, None] - pri.swapaxes(1, 2) @ mult) / len(inputs)
    loss = -(target * np.log(predicted)).sum((1, 2)) / len(inputs)
    return dw, dh, loss


class Future:
    def __init__(self, seed, arms=ARMS):
        self.arms = arms
        self.n = len(arms)
        self.ix = np.arange(self.n)
        g = rng(seed, 0)
        self.w = Adam(np.repeat(g.normal(0, 0.13, (1, D, 3)), self.n, axis=0), rate=RATE)
        self.d = Adam(np.repeat(g.normal(0, 0.15, (1, 3, 3, 3)), self.n, axis=0), rate=RATE)
        self.teacher = self.w.w.copy()
        self.readout = np.ones((self.n, 3, 3))
        self.fixed = np.array([k == "frozen" for k in arms])
        self.wrong = np.array([k == "wrong" for k in arms])
        self.temper = np.array(
            [0.25 if k in ("sharp", "balance", "wrong", "scramble") else 1.0 for k in arms]
        )
        self.scale = np.array([k in ("balance", "even", "wrong", "scramble") for k in arms])
        self.pending = None

    def predict(self, x):
        if self.pending is not None:
            raise RuntimeError("feedback missing")
        pre = encode(x)[SHIFT]
        raw = pre @ self.w.w
        # Each location transmits one symbol to the predictor, not its three probabilities.
        code = raw.argmax(-1)
        heads = self.d.w.argmax(-1)
        predicted = heads[self.ix[:, None, None], np.arange(3)[None, :, None], code[:, None, :]]
        decode = self.readout.argmax(-1)
        read = decode[self.ix[:, None, None], predicted]
        self.pending = pre, raw, predicted
        return code, predicted, read

    def commit(self, planned, executed):
        if self.pending is None or len(self.pending) != 3:
            raise RuntimeError("unpaired commitment")
        x, raw, pred = self.pending
        self.pending = x, raw, pred[:, executed], planned, executed

    def targets(self, next_x, permutation):
        # Only called on receipt. The target side is not differentiated.
        target = softmax((encode(next_x) @ self.teacher) / self.temper[:, None, None])
        if self.scale.any():
            target[self.scale] = match_balance(target[self.scale])
        for i, arm in enumerate(self.arms):
            if arm == "direct":
                target[i] = EYE[next_x[:, 0]]
            elif arm == "scramble":
                target[i] = target[i, permutation]
        return target

    def receive(self, next_x, permutation):
        if self.pending is None or len(self.pending) != 5:
            raise RuntimeError("no executed reply")
        x, raw, pred, planned, executed = self.pending
        self.pending = None
        seen = next_x[:, 0]
        counts = self.ix[:, None] * 9 + pred * 3 + seen
        self.readout *= 0.98
        self.readout += np.bincount(counts.ravel(), minlength=9 * self.n).reshape(self.n, 3, 3)
        action = np.where(self.wrong, planned, executed)
        target = self.targets(next_x, permutation)
        dw, dh, loss = gradients(x, softmax(raw), self.d.w[self.ix, action], target)
        dw[self.fixed] = 0
        full = np.zeros_like(self.d.w)
        full[self.ix, action] = dh
        self.w.update(dw)
        self.d.update(full)
        update = ~self.fixed
        self.teacher[update] = self.teacher[update] * EMA + (1 - EMA) * self.w.w[update]
        return loss


def setup(seed):
    g = rng(seed, 1)
    order = np.r_[0, g.permutation(np.arange(1, CHANNELS))]
    kinds = PERMS[g.integers(6, size=CHANNELS)]
    effect = g.permutation(3)[(g.permutation(3)[:, None] + g.permutation(3)[None, :]) % 3]
    return np.argsort(order), kinds, effect


class Scene:
    def __init__(self, seed, n):
        self.perm, self.kinds, self.effect = setup(seed)
        self.keep = self.perm < n
        self.hidden = rng(seed, 2).integers(3, size=CELLS, dtype=np.int8)
        self.turns = rng(seed, 3)
        self.frames = rng(seed, 4)
        self.current = self.view()

    def view(self):
        measurements = self.kinds[np.arange(CHANNELS), self.hidden[:, None]]
        erasure = self.frames.integers(100, size=measurements.shape, dtype=np.int8) < 15
        other = self.frames.integers(3, size=measurements.shape, dtype=np.int8)
        return np.where(self.keep & ~erasure, measurements, other)

    def advance(self, r):
        actual = self.effect[r, self.hidden[SHIFT]]
        mask = self.turns.integers(100, size=CELLS, dtype=np.int8) < 10
        self.hidden = np.where(mask, self.turns.integers(3, size=CELLS, dtype=np.int8), actual)
        self.current = self.view()
        return self.current
