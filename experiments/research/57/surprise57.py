"""Isolate execution noise. Let a second learner use what really happened."""

from copy import deepcopy

from binding57 import EYE, Bind, np
from run57 import Input, N, World, launch, play, warmup

SEEDS = tuple(range(5901, 5933))
MODES = ("raw", "residual", "exact", "observed")
RATES = (0, 2, 20)


class Steady(Input):
    def __init__(self, seed, rate):
        super().__init__(seed)
        self.turn = 0
        self.skip = np.random.default_rng([57, seed, 31]).integers(100, size=N) < rate


class Extra(Bind):
    def __init__(self, mode, rate):
        super().__init__("residual")
        self.mode = mode
        self.matrix = np.full((3, 3), rate / 200.0)
        np.fill_diagonal(self.matrix, 1 - rate / 100.0)

    def learn(self, signs, q, prior, sent, observed, plan):
        if self.mode in ("raw", "residual"):
            return super().learn(signs, q, prior, sent, observed, plan)
        if self.mode == "exact":
            diff = q[sent] - self.matrix[plan] @ q
        elif self.mode == "observed":
            diff = EYE[observed].ravel() - prior @ q
        else:
            raise ValueError(self.mode)
        self.score *= 0.995
        self.score += signs[:, None] * diff
        self.steps += 1


def run(seed):
    for rate in RATES:
        inp, env = Steady(seed, rate), World(seed)

        def create(mode, known, rate=rate):
            return Extra(mode, rate if mode == "exact" else 0)

        shared, options = warmup(seed, inp, env, ("note",), MODES, create)
        for (_, mode), belief in options.items():
            a = deepcopy(shared)
            a.binding = deepcopy(belief)
            for row in play(seed, inp, deepcopy(env), a, "note", mode):
                yield {**row, "case": "rate" + str(rate)}


if __name__ == "__main__":
    launch(run, SEEDS, "surprise")
