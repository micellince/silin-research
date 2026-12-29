"""The location of evidence and the value it supports can move on different clocks."""

from copy import deepcopy

from binding57 import BITS, EYE, np
from return57 import CUTS, Returning
from run57 import WARM, World, launch, play, warmup
from surprise57 import Extra

SEEDS = tuple(range(6101, 6133))
ARMS = ("observed", "split", "locked")
SCENES = ("stable", "moved")


class Switch(Returning):
    def __init__(self, seed, scene):
        super().__init__(seed, 2)
        if scene not in SCENES:
            raise ValueError(scene)
        self.moved = scene == "moved"
        options = [j for j in range(BITS) if j not in (self.a, self.b)]
        self.temp = int(np.random.default_rng([57, seed, 42]).choice(options))

    def target_bit(self, t):
        if self.moved and WARM + 1024 <= t < WARM + 2048:
            return self.temp
        return self.a

    def bits(self, t, key, hit, alt, note):
        r = super().bits(t, key, hit, alt, note)
        if self.target_bit(t) != self.a:
            r ^= self.flip
            r[self.a], r[self.temp] = r[self.temp], r[self.a]
            r ^= self.flip
        return r


class Split(Extra):
    def __init__(self, method, known=None):
        if method not in ARMS or known is not None:
            raise ValueError(method)
        super().__init__("observed", 0)
        self.method = method
        self.link = None
        self.mass = np.full((BITS, 12, 3, 2), 1 / 6)

    def choice(self):
        bit, slot = super().choice()
        if self.method == "observed" or self.steps < WARM:
            return bit, slot
        if self.method == "locked":
            bit, slot = self.link
        if slot < 0:
            return -1, -1
        j = slot // 3
        value = int(self.mass[bit, j].sum(-1).argmax())
        return bit, j * 3 + value

    def learn(self, signs, q, prior, sent, observed, plan):
        super().learn(signs, q, prior, sent, observed, plan)
        if self.method == "observed":
            return
        if self.method == "locked" and self.steps == WARM:
            self.link = super().choice()
        aligned = signs[:, None, None] * (2 * EYE[observed] - 1)
        self.mass[..., 0] *= 0.5 + 0.2 * aligned
        self.mass[..., 1] *= 0.5 - 0.2 * aligned
        self.mass *= 0.99 / self.mass.sum((2, 3), keepdims=True)
        self.spread()

    def spread(self):
        self.mass += 0.01 / 6


def run(seed):
    env = World(seed)
    shared, links = warmup(seed, Switch(seed, "stable"), env, ("note",), ARMS, Split)
    for scene in SCENES:
        u = Switch(seed, scene)
        for (_, method), link in links.items():
            a = deepcopy(shared)
            a.binding = deepcopy(link)
            for row in play(seed, u, deepcopy(env), a, "note", method, CUTS):
                assert row["other"] + row["goal"] <= row["end"] - row["begin"] + 1
                yield {**row, "case": scene}


if __name__ == "__main__":
    launch(run, SEEDS, "split")
