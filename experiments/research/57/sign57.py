"""Preserve the evidence for cue orientation when mixing possible desired values."""

from copy import deepcopy

from run57 import WARM, World, launch, play, warmup
from split57 import CUTS, Split, Switch

SEEDS = tuple(range(6201, 6233))
ARMS = ("observed", "split", "direction")
CASES = ("steady", "reverse")


class Sign(Switch):
    def __init__(self, seed, scene):
        super().__init__(seed, "stable")
        if scene not in CASES:
            raise ValueError(scene)
        self.inverted = scene == "reverse"

    def bits(self, t, key, hit, alt, note):
        r = super().bits(t, key, hit, alt, note)
        if self.inverted and WARM + 1024 <= t < WARM + 2048:
            r[self.a] = not r[self.a]
        return r


class Direction(Split):
    def __init__(self):
        super().__init__("split")

    def spread(self):
        # Parent has already normalized the posterior to sum to .99.
        direction = self.mass.sum(axis=2, keepdims=True) / 0.99
        self.mass += direction * (0.01 / 3)


def create(method, known=None):
    return Direction() if method == "direction" else Split(method, known)


def run(seed):
    env = World(seed)
    shared, links = warmup(seed, Sign(seed, "steady"), env, ("note",), ARMS, create)
    for scene in CASES:
        u = Sign(seed, scene)
        for (_, method), link in links.items():
            a = deepcopy(shared)
            a.binding = deepcopy(link)
            for row in play(seed, u, deepcopy(env), a, "note", method, CUTS):
                assert row["other"] + row["goal"] <= row["end"] - row["begin"] + 1
                assert abs(a.binding.mass.sum((2, 3)) - 1).max() < 1e-12
                yield {
                    **row,
                    "case": scene,
                    "zero_sign": int((a.binding.mass.sum(2) == 0).sum()),
                }


if __name__ == "__main__":
    launch(run, SEEDS, "sign")
