"""Learn who reacts to an actual answer without knowing where the reaction is."""

import sys
from operator import index
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "55"), str(ROOT / "53")]
try:
    from cycle55 import CELLS, Executor, Phys, checked, np, require
    from world53 import EYE as EYE
    from world53 import SHIFT as SHIFT
    from world53 import Future as Future
    from world53 import World as World
finally:
    del sys.path[:2]

BITS = 8
MODES = ("blind", "known", "raw", "residual")
WIDTH = 12 * 3


class Bind:
    """Anonymous message positions by sensor, value. No winner during training."""

    def __init__(self, mode, known=None):
        if mode not in MODES or (known is None) != (mode != "known"):
            raise ValueError(mode)
        self.mode = mode
        self.known = None if known is None else require(known, BITS)
        self.score = np.zeros((BITS, WIDTH))
        self.steps = 0

    def choice(self):
        if self.mode == "blind":
            return -1, -1
        a = np.abs(self.score)
        if self.known is not None:
            v = a[self.known]
            return (self.known, v.argmax()) if v.max() > 1e-12 else (-1, -1)
        if a.max() < 1e-12:
            return -1, -1
        return divmod(int(a.argmax()), WIDTH)

    def learn(self, signs, q, prior, sent, observed, plan):
        if self.mode != "blind":
            center = prior @ q if self.mode == "residual" else q.mean(0)
            self.score *= 0.995
            self.score += signs[:, None] * (q[sent] - center)
        self.steps += 1


class Loop:
    """Each inbox is consumed once. Its focus is for the next decision."""

    def __init__(self, seed, grid, focus, bitlink):
        self.x = checked(grid)
        self.focus = require(focus, CELLS)
        self.network = Phys(seed, self.x)
        self.binding = bitlink
        self.actor = Executor()
        self.done = 0
        self.stage = "ready"

    def expect(self, stage, ticket):
        if self.stage != stage or index(ticket) != self.done + 1:
            raise RuntimeError("out of order or duplicate")

    def suggest(self, ticket, ranks, override=None):
        self.expect("ready", ticket)
        if override is not None:
            override = require(override)
        ranks = np.asarray(ranks)
        if ranks.shape != (3,) or sorted(ranks.tolist()) != [0, 1, 2]:
            raise ValueError("tie order")
        self.network.predict(self.x)
        self.q = self.network.sensor([self.focus])[0].reshape(3, WIDTH)
        self.mapping = self.actor.transition("rows")
        bit, k = self.binding.choice()
        values = self.mapping @ self.q[:, k] if k >= 0 else np.zeros(3)
        self.plan = (
            int((values.round(12) - ranks * 1e-14).argmax()) if override is None else override
        )
        self.stage = "planned"
        return self.plan, bit

    def execute(self, ticket, sent):
        self.expect("planned", ticket)
        self.sent = require(sent)
        self.network.commit(self.plan, self.sent)
        self.actor.record(self.plan, self.sent)
        self.stage = "sent"

    def receive(self, ticket, grid, focus, digits, other=()):
        self.expect("sent", ticket)
        x, i = checked(grid), require(focus, CELLS)
        records = ((self.binding, digits), *other)
        for _, b in records:
            if b.shape != (BITS,) or b.dtype != np.bool_:
                raise ValueError("message bits")
        # Extra bindings share only the common random warmup, never an active choice.
        for link, bits in records:
            link.learn(
                2.0 * bits - 1, self.q, self.mapping[self.plan], self.sent, x[self.focus], self.plan
            )
        self.network.observe(x)
        self.done += 1
        self.x, self.focus = x, i
        self.plan = self.sent = self.mapping = self.q = None
        self.stage = "ready"
