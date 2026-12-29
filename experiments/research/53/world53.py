"""Two independent predictable fields. Only the scalar reply changes its source."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "52"))
try:
    from latent52 import CELLS, CHANNELS, PERMS, SHIFT, np
    from latent52 import EYE as EYE
    from latent52 import Future as Future
finally:
    sys.path.pop(0)


def rng(seed, idx):
    return np.random.default_rng([53, seed, idx])


def book(g):
    return g.permutation(3)[(g.permutation(3)[:, None] + g.permutation(3)[None, :]) % 3]


class World:
    def __init__(self, seed):
        g = rng(seed, 1)
        self.assignment = g.permutation([0] * 3 + [1] * 3 + [2] * 6)
        self.views = PERMS[g.integers(6, size=CHANNELS)]
        self.naming = PERMS[g.integers(6, size=2)]
        self.rule = np.stack([book(g), book(g)])
        self.stream = rng(seed, 2)
        self.sensor = rng(seed, 3)
        self.label = rng(seed, 4)
        self.hidden = self.stream.integers(3, size=(2, CELLS), dtype=np.int8)
        self.obs = self.observe()
        self.actions = 0

    def observe(self):
        h = self.hidden[np.minimum(self.assignment, 1)].T
        res = self.views[np.arange(CHANNELS), h]
        erase = self.sensor.integers(100, size=res.shape, dtype=np.int8) < 15
        random = self.sensor.integers(3, size=res.shape, dtype=np.int8)
        return np.where(erase | (self.assignment == 2), random, res).astype(np.int8)

    def step(self, r, idx, which):
        self.actions += 1
        # Only for evaluating hypothetical options. No additive noise on these reference scores.
        potential = self.naming[which, self.rule[which, :, self.hidden[which, SHIFT[idx]]]]
        predicted = self.rule[np.arange(2)[:, None], r, self.hidden[:, SHIFT]]
        random = self.stream.integers(3, size=(2, CELLS), dtype=np.int8)
        noisy = self.stream.integers(10, size=(2, CELLS), dtype=np.int8) == 0
        self.hidden = np.where(noisy, random, predicted)
        self.obs = self.observe()
        y = self.naming[which, self.hidden[which, idx]]
        if self.label.integers(100) < 15:
            y = self.label.integers(3)
        return self.obs, y, potential

    def reference(self, which):
        j = np.where(self.assignment == which)[0][0]
        return j, self.naming[which][self.views[j].argsort()]
