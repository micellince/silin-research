"""A-B-A with no direct switch signal. Learn an expectation from the individual's own past."""

from copy import deepcopy

from binding57 import EYE, Bind, np
from run57 import WARM, Input, World, launch, play, warmup
from surprise57 import Extra

SEEDS = tuple(range(6001, 6033))
MODES = ("residual", "observed", "history", "fast")
RATES = (0, 20)
CUTS = (0,) + tuple(t + w for t in (0, 1024, 2048) for w in (64, 256, 512, 1024))
J = np.arange(12)


class Returning(Input):
    def __init__(self, seed, rate):
        size = WARM + CUTS[-1]
        super().__init__(seed, size)
        g = np.random.default_rng([57, seed, 38])
        self.turn = 0
        self.skip = g.integers(100, size=size) < rate
        self.second = int((self.need[self.target] + g.integers(1, 3)) % 3)

    def outcome(self, env, t, p, action):
        x, (met, _, note) = super().outcome(env, t, p, action)
        alt = env.hidden[self.target, self.focus[t]] == self.second
        if WARM + 1024 <= t < WARM + 2048:
            return x, (alt, met, note)
        return x, (met, alt, note)


class History(Bind):
    def __init__(self, mode):
        if mode not in ("history", "fast"):
            raise ValueError(mode)
        super().__init__("residual")
        self.mode = mode
        self.readings = np.zeros((3, 12, 3, 3))
        self.keep = 0.98 if mode == "fast" else 0.995

    def learn(self, signs, q, prior, sent, observed, plan):
        # q is locked before the action. No new reading enters the expectation.
        predicted = q[plan].reshape(12, 3).argmax(-1)
        previous = self.readings[plan, J, predicted] + 0.1
        actual = EYE[observed]
        diff = actual - previous / previous.sum(-1, keepdims=True)
        self.score *= self.keep
        self.score += signs[:, None] * diff.ravel()
        self.readings[plan, J, predicted] += actual
        self.steps += 1


def create(mode, known=None):
    if mode in ("history", "fast"):
        return History(mode)
    return Extra(mode, 0)


def run(seed):
    for rate in RATES:
        inp, env = Returning(seed, rate), World(seed)
        shared, options = warmup(seed, inp, env, ("note",), MODES, create)
        for (_, mode), belief in options.items():
            a = deepcopy(shared)
            a.binding = deepcopy(belief)
            for row in play(seed, inp, deepcopy(env), a, "note", mode, CUTS):
                if mode in ("history", "fast"):
                    assert a.binding.readings.sum() == 12 * (WARM + row["end"])
                assert row["goal"] + row["other"] <= row["end"] - row["begin"] + 1
                yield {**row, "case": "rate" + str(rate)}


if __name__ == "__main__":
    launch(run, SEEDS, "return")
