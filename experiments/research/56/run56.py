"""Only the simulator and offline scoring know which of two latent fields is desired."""

import sys
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from implicit56 import ARMS, CELLS, Decision, M, direction, np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "53"))
try:
    from feedback_save import write
    from world53 import World
finally:
    sys.path.pop(0)
    sys.path.pop(0)

SEEDS = tuple(range(5601, 5633))
WARM = 512
CUTS = (0, 1, 16, 64, 512, 1536, 2048)
CASES = ("same", "flip", "switch", "absent")
N = WARM + CUTS[-1]


def stream(seed, k):
    return np.random.default_rng([56, seed, k])


class Inputs:
    def __init__(self, seed):
        self.offset = stream(seed, 1).integers(1, CELLS // 2 + 1, size=N)
        self.direct = stream(seed, 2).integers(4, size=N)
        self.edit = stream(seed, 3).integers(4, size=N) == 0
        self.change = stream(seed, 4).integers(1, 3, size=N)
        self.ranks = stream(seed, 5).random((N, 3)).argsort(-1)
        self.free = stream(seed, 6).integers(3, size=WARM)
        self.first = stream(seed, 7).integers(CELLS)
        self.which = stream(seed, 8).integers(2)
        self.goals = stream(seed, 9).permutation(3)

    def reply(self, t, p):
        return int((p + self.edit[t] * self.change[t]) % 3)


def prompt(t, u, world, pos, actual, case):
    grid, _, _ = world.step(actual, pos, u.which)
    # The scalar and diagnostic chart used in study 53 are discarded.
    old = bool(world.hidden[u.which, pos] == u.goals[0])
    alt = bool(world.hidden[1 - u.which, pos] == u.goals[1])
    cause = old if case in ("same", "flip", "decoy") else alt
    n = 3 if cause else 1
    if case == "flip":
        n = 4 - n
    if case == "absent":
        n = 2
    forward = u.direct[t] < n
    delta = u.offset[t] if forward else -u.offset[t]
    nx = int((pos + delta) % CELLS)
    assert forward == direction(pos, nx)
    return grid, nx, old, alt


def start(seed):
    u = Inputs(seed)
    w = World(seed)
    seen = set()
    a = {k: Decision(seed, w.obs, u.first, k) for k in ARMS}
    # Train one physics model plus the table. Other arms in this common prefix
    # see the very same transitions; only their connector priors can differ.
    for t in range(WARM):
        i = a["both"].i
        seen.add(i)
        for name in ("both", "table"):
            assert a[name].predict(u.ranks[t], u.free[t]) == u.free[t]
        r = u.reply(t, u.free[t])
        for name in ("both", "table"):
            a[name].execute(r)
        x, j, _, _ = prompt(t, u, w, i, r, "same")
        for name in ARMS:
            if name in ("both", "table"):
                a[name].receive(x, j)
            else:
                a[name].lens.learn(x[i], direction(i, j))
    for name in ("fixed", "freeze", "blind"):
        old = a[name].lens
        a[name] = deepcopy(a["both"])
        a[name].lens = old
    a["freeze"].lens.stopped = True
    np.testing.assert_array_equal(a["both"].lens.p, a["freeze"].lens.p)
    return u, w, a, seen


def session(seed, state, case, name, cuts=CUTS, trace=None):
    u, w0, actors, used = state
    seen = used.copy()
    a = deepcopy(actors[name])
    w = deepcopy(w0)
    for k, end in enumerate(cuts[1:]):
        begin = cuts[k] + 1
        row = dict(
            seed=seed,
            case=case,
            arm=name,
            begin=begin,
            end=end,
            edited=0,
            forward=0,
            hit=0,
            loss=0,
            plus=0,
            none=0,
            fresh=0,
            goal=0,
            novel=0,
        )
        alternate = novel_other = 0
        for t in range(WARM + begin - 1, WARM + end):
            i = a.i
            new = i not in seen
            seen.add(i)
            row["fresh"] += int(new)
            row["plus"] += round(a.lens.p[:M].sum() * 1e6)
            row["none"] += round(a.lens.p[-1] * 1e6)
            p = a.predict(u.ranks[t])
            issued = u.reply(t, p)
            pr = a.execute(issued)
            grid, j, old, alt = prompt(t, u, w, i, issued, case)
            f = direction(i, j)
            score = int(old if case in ("same", "flip") else alt)
            row["edited"] += int(p != issued)
            row["forward"] += int(f)
            row["hit"] += int((pr >= 0.5) == f)
            row["loss"] += round(-np.log(pr if f else 1 - pr) * 1e6)
            row["goal"] += score
            row["novel"] += int(new) * score
            alternate += int(alt)
            novel_other += int(new and alt)
            if trace is not None:
                trace.append((i, p, issued, pr, j, grid.tobytes(), a.lens.p.tobytes()))
            # Feed no private flag, score, intended value or feedback field into the learner.
            a.receive(grid, j)
        assert a.physical.steps == w.actions == WARM + end
        assert a.lens.steps == dict(freeze=WARM, blind=0).get(name, WARM + end)
        yield row
        if case == "same":
            # A second evaluation of the very same observable world.
            yield dict(row, case="decoy", goal=alternate, novel=novel_other)
    assert w0.actions == WARM and actors[name].physical.steps == WARM


def run(seed):
    state = start(seed)
    for case in CASES:
        for name in ARMS:
            yield from session(seed, state, case, name)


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
        write(a.out / "walk" / f"{s}.csv", run(s))
        print(s, "done", flush=True)
