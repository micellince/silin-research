"""Exploratory follow-up. Compete with predictors that have seen only recent feedback."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

from learn47 import ARMS, EYE, Learners, np
from run47 import WORLDS, episodes, process, rng, simulation

NEW = tuple(range(4749, 4797))
KINDS = WORLDS + ("mixed", "bursts")
NAMES = ARMS[:-1] + ("restart",)
WIDTH = 8


class Restart(Learners):
    def __init__(self, start):
        super().__init__(start)
        self.shifter = np.arange(9)
        self.scratch = np.full((self.n, WIDTH, 9, 3), 1 / 3)
        self.strength = np.zeros((self.n, WIDTH + 1))
        self.strength[:, 0] = 1.0
        self.long = None

    def estimates(self):
        combined = super().estimates()
        self.long = combined[-self.n :].copy()
        current = self.strength[:, 0, None, None]
        shorter = np.einsum("bh,bhkj->bkj", self.strength[:, 1:], self.scratch)
        combined[-self.n :] = current * self.long + 0.08 * (1 - current) + 0.76 * shorter
        return combined

    def learn(self, key, outcome):
        assert self.long is not None
        k, y = key[-1], outcome[-1]
        updated = self.scratch[self.j, :, k] * (0.08 + 0.76 * EYE[y][:, None, :])
        prob = updated.sum(2)
        self.scratch[self.j, :, k] = updated / prob[:, :, None]
        self.strength[:, 0] *= self.long[self.j, k, y]
        self.strength[:, 1:] *= prob
        self.long = None
        self.strength /= self.strength.sum(1, keepdims=True)
        added = super().learn(key, outcome)
        slot = (self.steps // 4) % WIDTH
        if self.steps % 4 == 0:
            self.scratch[:, slot] = 1 / 3
            self.strength[:, 0] += self.strength[:, 1 + slot]
            self.strength[:, 1 + slot] = 0
        self.strength *= 0.99
        self.strength[:, 0] += 0.005
        self.strength[:, 1 + slot] += 0.005
        return added

    def verify(self):
        super().verify()
        for x in (self.scratch, self.strength):
            np.testing.assert_allclose(x.sum(-1), 1.0, atol=1e-12)
            assert x.min() >= 0 and np.isfinite(x).all()


def challenges(seeds, kind):
    if kind in WORLDS:
        return episodes(seeds, kind)
    scene = episodes(seeds, "fresh" if kind == "mixed" else "repeat")
    for j, s in enumerate(seeds):
        g = rng(s, 67)
        if kind == "mixed":
            a = scene.tables[j]
            for i in range(2, len(a)):
                style = g.integers(3)
                if style == 0:
                    choices = np.flatnonzero((a[:i] != a[i - 1]).any(-1))
                    a[i] = a[g.choice(choices)]
                elif style == 1:
                    row = 3 * g.integers(3)
                    col = row + g.permutation(3)[:2]
                    a[i] = a[i - 1]
                    a[i, col] = a[i, col[::-1]]
                else:
                    while True:
                        candidate = np.stack([g.permutation(3) for _ in range(3)]).reshape(9)
                        if (a[:i] != candidate).any(-1).all():
                            break
                    a[i] = candidate
                assert (a[i] != a[i - 1]).any()
        elif kind == "bursts":
            start = 0
            for width in scene.lengths[j]:
                window = scene.replace[start : start + width, j]
                amount = window.sum()
                window[:] = False
                window[(g.integers(width) + np.arange(amount)) % width] = True
                start += width
        else:
            raise ValueError(kind)
    return scene


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--world", choices=KINDS)
    args = parser.parse_args()
    for name in KINDS if args.world is None else (args.world,):
        process(
            name, args.out / "restart", NEW, challenges, partial(simulation, factory=Restart), NAMES
        )
