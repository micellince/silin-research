"""Only the simulator scores the two outcomes. No targets are sent to the learner."""

import sys
from argparse import ArgumentParser
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

from binding57 import BITS, CELLS, MODES, SHIFT, Bind, Loop, World, np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_save import write
finally:
    sys.path.pop(0)

SEEDS = tuple(range(5701, 5733))
CASES = ("clean", "note", "dual")
WARM = 512
CUTS = (0, 64, 512, 1024, 1088, 1536, 2048)
N = WARM + CUTS[-1]


class Input:
    def __init__(self, seed, steps=N):
        g = np.random.default_rng([57, seed])
        self.target = int(g.integers(2))
        self.other = 1 - self.target
        self.need = g.integers(3, size=2)
        self.flip = g.integers(2, size=BITS).astype(bool)
        self.a, self.b = map(int, g.permutation(BITS)[:2])
        self.focus = g.integers(CELLS, size=steps + 1)
        self.rank = g.random((steps, 3)).argsort(-1)
        self.plan = g.integers(3, size=WARM)
        self.skip = g.integers(5, size=steps) == 0
        self.change = g.integers(1, 3, size=steps)
        self.turn = int(g.integers(1, 3))
        self.noise = g.integers(100, size=(steps, BITS))

    def emit(self, t, p):
        base = (p + self.turn * int(t >= WARM + 1024)) % 3
        return int((base + self.skip[t] * self.change[t]) % 3)

    def target_bit(self, t):
        return self.a

    def bits(self, t, key, hit, alt, note):
        if key not in CASES:
            raise ValueError(key)
        u = self.noise[t]
        r = u < 50
        r[self.a] = hit ^ (u[self.a] < 25)
        if key == "note":
            r[self.b] = note ^ (u[self.b] < 2)
        if key == "dual":
            r[self.b] = alt ^ (u[self.b] < 25)
        return self.flip ^ r

    def outcome(self, env, t, p, action):
        i = self.focus[t]
        k = self.other
        v = env.rule[k, p, env.hidden[k, SHIFT[i]]]
        # A local note follows the original plan only.
        note = v == self.need[k]
        x, _, _ = env.step(action, i, self.target)
        met = env.hidden[:, i] == self.need
        return x, (met[self.target], met[k], note)


def warmup(seed, inp, env, cases=CASES, modes=MODES, link_type=Bind):
    options = {(c, m): link_type(m, inp.a if m == "known" else None) for c in cases for m in modes}
    primary = (cases[0], modes[0])
    a = Loop(seed, env.obs, inp.focus[0], options[primary])
    for t, action in enumerate(inp.plan):
        ticket = t + 1
        plan, _ = a.suggest(ticket, inp.rank[t], override=action)
        sent = inp.emit(t, plan)
        a.execute(ticket, sent)
        grid, results = inp.outcome(env, t, plan, sent)
        messages = {c: inp.bits(t, c, *results) for c in cases}
        extra = [(b, messages[c]) for (c, m), b in options.items() if (c, m) != primary]
        a.receive(ticket, grid, inp.focus[t + 1], messages[primary[0]], extra)
    assert all(a.steps == WARM for a in options.values())
    return a, options


def play(seed, inp, env, a, case, mode, cuts=CUTS, trace=None):
    for b, end in pairwise(cuts):
        row = {
            "seed": seed,
            "case": case,
            "arm": mode,
            "begin": b + 1,
            "end": end,
            "goal": 0,
            "other": 0,
            "match": 0,
            "foil": 0,
            "blank": 0,
            "edits": 0,
            "guess": 0,
        }
        for t in range(WARM + b, WARM + end):
            ticket = t + 1
            assert a.focus == inp.focus[t]
            p, pos = a.suggest(ticket, inp.rank[t])
            sent = inp.emit(t, p)
            row["edits"] += int(sent != p)
            row["guess"] += int(a.mapping[p].argmax() == sent)
            row["match"] += int(pos == inp.target_bit(t))
            row["foil"] += int(pos == inp.b)
            row["blank"] += int(pos < 0)
            a.execute(ticket, sent)
            x, outcomes = inp.outcome(env, t, p, sent)
            digits = inp.bits(t, case, *outcomes)
            a.receive(ticket, x, inp.focus[t + 1], digits)
            row["goal"] += int(outcomes[0])
            row["other"] += int(outcomes[1])
            if trace is not None:
                trace.append(
                    (p, sent, x.tobytes(), digits.tobytes(), pos, a.binding.score.tobytes())
                )
        assert (
            a.done
            == a.binding.steps
            == a.network.steps
            == a.actor.steps
            == env.actions
            == WARM + end
        )
        yield row


def run(seed, dataset=Input, cases=CASES, modes=MODES):
    inp, env = dataset(seed), World(seed)
    shared, options = warmup(seed, inp, env, cases, modes)
    for (case, mode), link in options.items():
        a = deepcopy(shared)
        a.binding = deepcopy(link)
        yield from play(seed, inp, deepcopy(env), a, case, mode)
    assert env.actions == shared.network.steps == WARM


def launch(worker, seeds, label):
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    assert 0 <= args.shard < args.parts
    for seed in seeds[args.shard :: args.parts]:
        write(args.out / label / (str(seed) + ".csv"), worker(seed))
        print(label, seed, "done", flush=True)


if __name__ == "__main__":
    launch(run, SEEDS, "hidden")
