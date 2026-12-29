"""A known, sparse code breaks the observational equivalence in study 56."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from implicit56 import CELLS, EYE, M, direction, np
from run56 import WARM, N, start, stream, write

SEEDS = tuple(range(5633, 5657))
NAMES = ("motion", "merged", "sparse", "mix")
RATES = (2, 20)
CASES = ("same", "decoy")
PARTS = (0, 16, 64, 512, 1536, 2048)


def read_distance(i, j):
    n = (j - i) % CELLS
    span = min(n, CELLS - n)
    if not span:
        raise ValueError("position has to move")
    return None if span > 2 else bool(span == 1)


def category(seen):
    return 0 if seen == 0 else 1 if seen <= 3 else 4 if seen <= 15 else 16


class Pair:
    def __init__(self, base, name):
        self.body = deepcopy(base.physical)
        self.current = base.reading.copy()
        self.i = base.i
        self.motion = deepcopy(base.lens)
        self.rare = np.full(M, 1 / M)
        self.share = 0.5
        self.count = 0
        self.name = name
        self.pending = False

    def weights(self):
        motion = self.motion.p[:M] + self.motion.p[M:-1] + self.motion.p[-1] / M
        if self.name == "sparse":
            return self.rare
        if self.name == "mix":
            return self.share * motion + (1 - self.share) * self.rare
        return motion

    def propose(self, ranks):
        if self.pending:
            raise RuntimeError("pending")
        self.body.predict(self.current)
        probabilities = self.body.sensor([self.i])[0].reshape(3, M)
        score = probabilities @ self.weights()
        self.pending = True
        return int((score.round(12) - ranks * 1.0e-14).argmax())

    def commit(self, p, r):
        if not self.pending:
            raise RuntimeError("not predicted")
        self.body.commit(p, r)

    def observe(self, grid, j):
        if not self.pending:
            raise RuntimeError("not sent")
        forward = direction(self.i, j)
        clue = read_distance(self.i, j)
        x = grid[self.i]
        if clue is not None:
            # Score before using either this direction or this explicit observation.
            ll = 0.2 + 0.6 * EYE[x].ravel()
            if not clue:
                ll = 1 - ll
            p = self.motion.p
            other = ll.mean()
            prob_m = (p[:M] + p[M:-1]) @ ll + p[-1] * other
            prob_s = self.rare @ ll
            x1 = self.share * prob_m
            self.share = 0.99 * x1 / (x1 + (1 - self.share) * prob_s) + 0.005
            self.rare = 0.995 * (self.rare * ll) / prob_s + 0.005 / M
            self.count += 1
            if self.name == "merged":
                p[:M] *= ll
                p[M:-1] *= ll
                p[-1] *= other
                p /= p.sum()
        self.motion.learn(x, forward)
        self.body.observe(grid)
        self.current = grid.copy()
        self.i = j
        self.pending = False


class Timing:
    def __init__(self, seed):
        self.occur = stream(seed, 20).integers(1000, size=N)
        self.error = stream(seed, 21).integers(10, size=N) == 0
        self.span = stream(seed, 22).integers(3, CELLS // 2 + 1, size=N)


def next_turn(t, u, v, env, i, r, case, rate):
    grid, _, _ = env.step(r, i, u.which)
    old = bool(env.hidden[u.which, i] == u.goals[0])
    other = bool(env.hidden[1 - u.which, i] == u.goals[1])
    success = old if case == "same" else other
    forward = u.direct[t] < (3 if old else 1)
    has = v.occur[t] < rate
    span = (1 if success != bool(v.error[t]) else 2) if has else v.span[t]
    j = int((i + (span if forward else -span)) % CELLS)
    assert direction(i, j) == forward
    return grid, j, success, has


def trial(seed, state, v, case, rate, name, cuts=PARTS, trace=None):
    u, orig, a, _ = state
    body = Pair(a["both"], name)
    env = deepcopy(orig)
    seen = 0
    for b, end in enumerate(cuts[1:]):
        rows = {}
        for t in range(WARM + cuts[b], WARM + end):
            assert seen == body.count
            k = category(seen)
            part = rows.setdefault(
                k,
                dict(
                    seed=seed,
                    case=case,
                    rate=rate,
                    arm=name,
                    begin=cuts[b] + 1,
                    end=end,
                    prior=k,
                    n=0,
                    edited=0,
                    clues=0,
                    before=seen,
                    goal=0,
                    share=0,
                ),
            )
            i = body.i
            p = body.propose(u.ranks[t])
            r = u.reply(t, p)
            body.commit(p, r)
            g, j, success, has = next_turn(t, u, v, env, i, r, case, rate)
            part["n"] += 1
            part["edited"] += int(p != r)
            part["goal"] += int(success)
            part["clues"] += int(has)
            if name == "mix":
                part["share"] += round(body.share * 1.0e6)
            if trace is not None:
                trace.append((i, p, r, j, body.share, success))
            seen += int(has)
            body.observe(g, j)
        yield from rows.values()
    assert (
        seen == body.count and body.body.steps == body.motion.steps == env.actions == WARM + cuts[-1]
    )


def run(seed):
    state = start(seed)
    v = Timing(seed)
    for rate in RATES:
        for case in CASES:
            for name in NAMES:
                yield from trial(seed, state, v, case, rate, name)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    assert 0 <= a.shard < a.parts
    for s in SEEDS[a.shard :: a.parts]:
        write(a.out / "clues" / (str(s) + ".csv"), run(s))
        print(s, "done", flush=True)
