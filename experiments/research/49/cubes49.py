"""A learned ternary hidden grid and a learned action-conditioned readout grid."""

import itertools
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402

SIDE = 9
CELLS = SIDE**3
OFFSETS = tuple(itertools.product((-1, 0, 1), repeat=3))
IDS = np.arange(CELLS).reshape(SIDE, SIDE, SIDE)
NEAR = np.stack([np.roll(IDS, tuple(-x for x in d), (0, 1, 2)).reshape(-1) for d in OFFSETS], -1)
PERMS = np.array(list(itertools.permutations(range(3))))
EYE = np.eye(3)
N = 28
SEEDS = tuple(range(4901, 4925))
ARMS = ("marginal", "one", "sample", "straight", "planned", "frozen", "direct")
AA = len(ARMS)
LR = 0.025


def rng(seed, index):
    return np.random.default_rng([seed, index])


def softmax(logit):
    # Exactly three categories, all intermediate transmissions are by argmax.
    a = np.exp(logit - logit.max(-1, keepdims=True))
    return a / (a[..., 0] + a[..., 1] + a[..., 2])[..., None]


def norm(v):
    return v / (v[..., 0] + v[..., 1] + v[..., 2])[..., None]


def initialization(s):
    g = rng(s, 0)
    return g.normal(0, 0.09, (N, 3)), g.normal(0, 0.19, (3, 3, 3)), g.normal(0, 0.09, (3, N, 3))


class Adam:
    def __init__(self, initial, rate=LR):
        self.w = initial
        self.m = np.zeros_like(initial)
        self.v = np.zeros_like(initial)
        self.step = 0
        self.rate = rate

    def update(self, g):
        self.step += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.99 * self.v + 0.01 * g * g
        self.w -= (
            self.rate
            / (1 - 0.9**self.step)
            * self.m
            / (np.sqrt(self.v / (1 - 0.99**self.step)) + 1e-8)
        )


def loss_grad(x, pri, decoder, y, hard=False):
    """One gradient per sample group. No simulator or action table here."""
    batch = np.arange(len(y))[:, None]
    dy = EYE[y]
    if hard:
        code = pri.argmax(-1)
        response = EYE[code]
        raw = decoder[batch, code]
        d = (softmax(raw) - dy) @ decoder.swapaxes(1, 2)
        dp = pri * (d - (pri * d).sum(-1, keepdims=True))
        conditional = softmax(decoder)
    else:
        conditional = softmax(decoder)
        likelihood = conditional.swapaxes(1, 2)[batch, y]
        response = norm(pri * likelihood)
        dp = pri - response
    enc = x.swapaxes(1, 2) @ dp / x.shape[1]
    dec = (response.sum(1)[:, :, None] * conditional - response.swapaxes(1, 2) @ dy) / x.shape[1]
    return enc, dec


def predict_code(raw, d):
    code = raw.argmax(-1)
    decode = d.argmax(-1)
    return code, decode


class Models:
    """The same weights serve every location. Arms and seeds have separate parameters."""

    def __init__(self, seeds):
        start = [initialization(s) for s in seeds]
        self.n = len(seeds)
        self.idx = np.arange(self.n)
        self.enc = Adam(np.repeat(np.stack([v[0] for v in start])[None], AA - 1, axis=0))
        self.dec = Adam(np.repeat(np.stack([v[1] for v in start])[None], AA - 1, axis=0))
        self.direct = Adam(np.stack([v[2] for v in start]))
        self.pending = None

    def forecast(self, x, focal):
        if self.pending is not None:
            raise RuntimeError("Feedback pending")
        raw = x[:-1] @ self.enc.w
        code, decode = predict_code(raw, self.dec.w)
        options = decode[np.arange(AA - 1)[:, None], self.idx, :, code[:, self.idx, focal]]
        focus = x[-1, self.idx, focal]
        direct = np.einsum("bn,brnk->brk", focus, self.direct.w).argmax(-1)
        self.pending = (x, raw, code, decode)
        return np.concatenate((options, direct[None]), axis=0)

    def commit(self, executed):
        if self.pending is None or len(self.pending) != 4:
            raise RuntimeError("No open decision")
        x, raw, code, decode = self.pending
        heads = decode[np.arange(AA - 1)[:, None], self.idx, executed[:-1]]
        hard = heads[np.arange(AA - 1)[:, None, None], self.idx[None, :, None], code]
        dl = x[-1] @ self.direct.w[self.idx, executed[-1]]
        self.pending = (x, raw, code, decode, executed.copy(), dl)
        return np.concatenate((hard, dl.argmax(-1)[None])), code

    def learn(self, proposed, y, positions):
        if self.pending is None or len(self.pending) != 6:
            raise RuntimeError("No committed reply")
        x, raw, _, _, sent, dl = self.pending
        credited = sent.copy()
        credited[4] = proposed[4]
        d = np.zeros_like(self.dec.w)
        h = np.zeros_like(self.enc.w)
        selected = self.dec.w[np.arange(AA - 1)[:, None], self.idx, credited[:-1]]
        j = self.idx[:, None]
        for a, amount in enumerate((CELLS, 1, 27, CELLS, CELLS)):
            if amount == CELLS:
                xi, ri, yi = x[a], raw[a], y[a]
            else:
                p = positions[:, :amount]
                xi, ri, yi = x[a, j, p], raw[a, j, p], y[a, j, p]
            dw, dr = loss_grad(xi, softmax(ri), selected[a], yi, a == 3)
            h[a] = dw
            d[a, self.idx, credited[a]] = dr
        self.enc.update(h)
        self.dec.update(d)
        gd = np.zeros_like(self.direct.w)
        gd[self.idx, sent[-1]] = x[-1].swapaxes(1, 2) @ (softmax(dl) - EYE[y[-1]]) / CELLS
        self.direct.update(gd)
        self.pending = None

    def verify(self):
        for obj in (self.enc, self.dec, self.direct):
            assert np.isfinite(obj.w).all() and obj.step == self.enc.step
        assert not self.enc.m[5].any() and not self.dec.m[5].any()
        assert self.pending is None
