"""An offline, ordered loop. It sees the executed action before it sees the next observation."""

import sys
from operator import index
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "54"))
try:
    from memory54 import CELLS, EYE, PERMS, Beliefs, Phys, np
finally:
    sys.path.pop(0)

ARMS = ("plan", "sent", "rows", "routes")
BOOKS = np.concatenate((0.94 * EYE[PERMS] + 0.02, np.full((1, 3, 3), 1 / 3)))


def require(v, n=3):
    x = index(v)
    if not 0 <= x < n:
        raise ValueError("unexpected number")
    return x


def checked(frame):
    x = np.asarray(frame)
    if x.shape != (CELLS, 12) or x.dtype.kind not in "iu" or x.min() < 0 or x.max() > 2:
        raise ValueError("expected a 729 x 12 categorical snapshot")
    return x.astype(np.int8, copy=True)


class Executor:
    def __init__(self):
        self.table = np.zeros((3, 3))
        self.mass = np.full(7, 1 / 7)
        self.steps = 0

    def transition(self, arm):
        if arm == "rows":
            v = self.table + 0.1
            return v / v.sum(1, keepdims=True)
        if arm == "routes":
            return (self.mass @ BOOKS.reshape(7, 9)).reshape(3, 3)
        return EYE

    def record(self, plan, action):
        self.table *= 0.9
        self.table[plan, action] += 1
        self.mass *= BOOKS[:, plan, action]
        self.mass *= 0.995 / self.mass.sum()
        self.mass += 0.005 / 7
        self.steps += 1


class Loop:
    def __init__(self, seed, initial, arm="rows"):
        if arm not in ARMS:
            raise ValueError(arm)
        self.seed = seed
        self.world = checked(initial)
        self.arm = arm
        self.net = Phys(seed, self.world)
        self.belief = Beliefs(1)
        self.actuator = Executor()
        self.finished = 0
        self.stage = "ready"
        self.focus = self.plan = self.sent = -1
        self.conditional = None
        self.prior = None

    def _expect(self, stage, ticket):
        if self.stage != stage or index(ticket) != self.finished + 1:
            raise RuntimeError("incorrect order or duplicate event")

    def _forecast(self):
        self.net.predict(self.world)
        options = self.net.sensor([self.focus])
        self.conditional = self.belief.forecast(options)[0, 0, 0]
        self.prior = self.actuator.transition(self.arm) @ self.conditional

    def predict(self, ticket, focus, goal, order, override=None):
        self._expect("ready", ticket)
        goal = require(goal)
        ranks = np.asarray(order)
        if ranks.shape != (3,) or sorted(ranks.tolist()) != [0, 1, 2]:
            raise ValueError("tie order")
        if override is not None:
            override = require(override)
        self.focus = require(focus, CELLS)
        self._forecast()
        self.plan = (
            int((np.round(self.prior[:, goal], 12) - ranks * 1e-14).argmax())
            if override is None
            else override
        )
        self.stage = "proposed"
        return self.plan, self.prior[self.plan].copy()

    def execute(self, ticket, issued):
        self._expect("proposed", ticket)
        self.sent = require(issued)
        credited = self.plan if self.arm == "plan" else self.sent
        self.net.commit(self.plan, credited)
        self.actuator.record(self.plan, self.sent)
        self.stage = "sent"
        return self.conditional[credited].copy()

    def observe(self, ticket, frame, feedback):
        self._expect("sent", ticket)
        new = checked(frame)
        label = -1 if feedback is None else require(feedback)
        self.net.observe(new)
        if label >= 0:
            self.belief.observe(new[self.focus], np.array([label]))
        self.world = new
        self.finished += 1
        self.focus = self.plan = self.sent = -1
        self.conditional = self.prior = None
        self.stage = "ready"
