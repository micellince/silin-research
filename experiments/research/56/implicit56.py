"""A complete message is (observed grid, focus). There is no explicit reaction field."""

import sys
from operator import index
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "54"))
try:
    from memory54 import CELLS, CHANNELS, EYE, Phys, normalize, np
finally:
    sys.path.pop(0)

from world53 import SHIFT  # noqa: E402

ARMS = ("both", "fixed", "freeze", "blind", "table")
M = CHANNELS * 3
J = np.arange(CHANNELS)


def direction(i, next_i):
    distance = (index(next_i) - index(i)) % CELLS
    if not 0 < distance < CELLS:
        raise ValueError("focus must change")
    return distance <= CELLS // 2


class Decoder:
    """One of the 36 sensor/value pairs might matter, with either orientation."""

    def __init__(self, name):
        if name not in ARMS:
            raise ValueError(name)
        self.name = name
        self.init = np.full(2 * M + 1, 0.9 / (2 * M))
        self.init[-1] = 0.1
        if name == "fixed":
            self.init[:M] *= 2
            self.init[M:-1] = 0
        self.p = self.init.copy()
        self.steps = 0
        self.stopped = name == "blind"

    def score(self, readings):
        # readings: distribution over the next 12 trits, one row per actual reply
        q = readings.reshape(3, M)
        positive = self.p[:M]
        negative = self.p[M:-1]
        match = q @ (positive + negative) + self.p[-1] / 3
        toward = 0.5 + ((q - 0.5) @ (positive - negative)) * 0.5
        return match, toward

    def learn(self, received, forward):
        if self.stopped:
            return
        # Use the *previous* location in the observation which has just arrived.
        support = 0.25 + 0.5 * EYE[received].ravel()
        if not forward:
            support = 1 - support
        self.p[:M] *= support
        self.p[M:-1] *= 1 - support
        self.p[-1] *= 0.5
        self.p = 0.995 * self.p / self.p.sum() + 0.005 * self.init
        self.steps += 1


class SingleTables:
    def __init__(self):
        self.steps = 0
        self.tab = np.ones((3, CHANNELS, 3, 3))
        self.base = J * 9
        self.state = None

    def predict(self, x):
        self.state = x[SHIFT]

    def sensor(self, positions):
        return np.stack([normalize(self.tab[:, J, self.state[i], :]) for i in positions])

    def commit(self, plan, sent):
        self.action = sent

    def observe(self, y):
        self.tab[self.action] += np.bincount(
            ((self.base + self.state * 3) + y).ravel(), minlength=CHANNELS * 9
        ).reshape(CHANNELS, 3, 3)
        self.steps += 1
        self.state = None


class Decision:
    """Train from the next raw question. Never receive the simulator's success criterion."""

    def __init__(self, seed, reading, position, name):
        self.physical = SingleTables() if name == "table" else Phys(seed, reading)
        self.reading = reading.copy()
        self.i = position
        self.lens = Decoder(name)
        self.stage = 0
        self.sent = self.plan = self.next_move = None

    def predict(self, ranks, force=None):
        if self.stage != 0:
            raise RuntimeError("missing feedback")
        self.physical.predict(self.reading)
        score, self.next_move = self.lens.score(self.physical.sensor([self.i])[0])
        # Symmetric replacement of suggestions preserves their ordering.
        self.plan = (
            int((np.round(score, 12) - 1e-14 * ranks).argmax()) if force is None else int(force)
        )
        self.stage = 1
        return self.plan

    def execute(self, issued):
        if self.stage != 1:
            raise RuntimeError("no suggestion")
        self.sent = issued
        self.physical.commit(self.plan, issued)
        self.stage = 2
        return float(self.next_move[issued])

    def receive(self, reading, position):
        if self.stage != 2:
            raise RuntimeError("no outgoing reply")
        forward = direction(self.i, position)
        self.physical.observe(reading)
        self.lens.learn(reading[self.i], forward)
        self.reading = reading.copy()
        self.i = position
        self.sent = self.plan = self.next_move = None
        self.stage = 0
