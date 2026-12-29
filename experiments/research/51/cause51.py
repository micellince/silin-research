"""A finite forward model. Consume only X, current Y, the reply and the arriving Y."""

import os
from itertools import permutations

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
import numpy as np  # noqa: E402

PERM = np.array(list(permutations(range(3))), np.int8)
TABLE = PERM.T.copy()
ARMS = ("only", "fixed", "fluid")
BASE = np.r_[np.full(30, 1 / 36), 1 / 6]
IDENTITY = np.eye(3)


class Filter:
    def __init__(self, history, start):
        self.history = history.copy()
        self.last = start.copy()
        self.n = len(start)
        assert self.history.shape == (self.n, 3)
        self.w = np.broadcast_to(BASE, (len(ARMS), self.n, 31)).copy()
        self.w[0] = 0
        self.w[0, :, :6] = 1 / 6
        self.open = None
        self.steps = 0

    def predict(self, x):
        if self.open is not None:
            raise RuntimeError("previous feedback not processed")
        # The first six terms use the proposed action. The next 24 do not change across actions.
        others = np.column_stack((x, self.history[:, 0], self.history[:, 2], self.last))
        codes = TABLE[others].reshape(self.n, 24)
        p = self.w[:, :, 0:6].sum(-1)
        first = self.w[:, :, :6] @ IDENTITY[PERM].reshape(6, 9)
        direct = first.reshape(len(ARMS), self.n, 3, 3)
        shared = np.stack([(self.w[:, :, 6:30] * (codes == k)).sum(-1) for k in range(3)], -1)
        prob = 0.05 + 0.85 * (direct + shared[:, :, None, :] + self.w[:, :, 30, None, None] / 3)
        self.open = (codes,)
        return prob, p

    def commit(self, r):
        if self.open is None or len(self.open) != 1:
            raise RuntimeError("no uncommitted forecast")
        self.open = (self.open[0], r.copy())

    def receive(self, y):
        if self.open is None or len(self.open) != 2:
            raise RuntimeError("no executed action")
        codes, r = self.open
        good = np.column_stack((TABLE[r], codes)) == y[:, None]
        self.w[:, :, :30] *= np.where(good, 0.9, 0.05)[None]
        self.w[:, :, 30] /= 3
        self.w /= self.w.sum(-1, keepdims=True)
        np.maximum(self.w[0, :, :6], 1e-200, out=self.w[0, :, :6])
        np.maximum(self.w[1], 1e-200, out=self.w[1])
        self.w[2] = 0.995 * self.w[2] + 0.005 * BASE
        self.w /= self.w.sum(-1, keepdims=True)
        self.last = y.copy()
        self.history[:, 1:] = self.history[:, :-1].copy()
        self.history[:, 0] = r
        self.steps += 1
        self.open = None
