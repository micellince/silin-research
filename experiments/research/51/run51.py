"""Paired numerical histories. No use of conversational text or real user data."""

import sys
from argparse import ArgumentParser
from pathlib import Path

from cause51 import ARMS, PERM, Filter, np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_save import write
finally:
    sys.path.pop(0)

SEEDS = tuple(range(5101, 5165))
CASES = ("reply", "cue", "lag1", "lag3", "continue", "noise", "switch")
RATES = (0, 2, 20, 250)  # per thousand
BLOCK = 1024
DURATION = BLOCK * 4
SWITCH = (0, 1, 3, 0)
CUTS = (0, 1, 16, 64, 512, 1024)
FIELDS = ("count", "changes", "right", "alt", "nll", "yes", "unknown", "no", "confidence")
TICKS = (0, 1, 2, 3, 4, 8, 16)


def sample(seed, steps):
    def g(i):
        return np.random.default_rng([seed, i])

    return (
        PERM[g(0).integers(6)],
        g(1).integers(3, size=4),
        g(2).integers(3, size=steps),
        g(3).integers(1000, size=steps),
        g(4).integers(1, 3, size=steps),
        g(5).integers(100, size=steps) < 15,
        g(6).integers(3, size=steps),
    )


def score(pr, certainty, sent, clean, seen, random, change):
    idx = np.arange(len(sent))
    equal = pr.argmax(-1) == clean
    alt = equal.sum(-1) - equal[:, idx, sent]
    alt[:, random] = 0
    certain = (certainty > 0.95).astype(int)
    never = (certainty < 0.05).astype(int)
    return np.stack(
        (
            np.ones_like(certain),
            np.broadcast_to(change, certain.shape),
            pr[:, idx, sent].argmax(-1) == seen,
            alt,
            np.rint(-np.log(pr[:, idx, sent, seen]) * 1e6),
            certain,
            1 - certain - never,
            never,
            np.rint(certainty * 1e6),
        ),
        axis=-1,
    ).astype(np.int64)


def simulate(seeds, rate, steps=DURATION, inspect=None, engine=Filter):
    n = len(seeds)
    keys = np.repeat(np.arange(n), len(CASES))
    case = np.tile(np.arange(len(CASES)), n)
    indices = np.arange(len(case))
    tab, h, x, edit, offset, noise, symbol = (
        np.stack(items) for items in zip(*(sample(s, steps) for s in seeds))
    )
    h = h[keys]
    tab = tab[keys]
    learner = engine(h[:, :3], h[:, 3])
    recent = h[:, :3].copy()
    y = h[:, 3].copy()
    summary = np.zeros((4, len(CUTS) - 1, len(ARMS), len(case), len(FIELDS)), np.int64)
    events = np.zeros((len(TICKS), len(ARMS), len(case), 5), np.int64)
    changes = np.zeros(len(case), int)
    for t in range(steps):
        b = t // BLOCK
        cue = x[keys, t]
        prob, belief = learner.predict(cue)
        different = edit[keys, t] < rate
        sent = (cue + offset[keys, t] * different) % 3
        learner.commit(sent)
        # Simulator only. 'clean' for other decisions is never sent to the learner.
        kind = np.where(case == 6, SWITCH[b], case)
        inputs = np.column_stack((sent, cue, recent[:, 0], recent[:, 2], y, symbol[keys, t]))
        common = inputs[indices, kind]
        clean = tab[indices[:, None], np.where(kind[:, None] == 0, np.arange(3), common[:, None])]
        outcome = np.where((kind == 5) | noise[keys, t], symbol[keys, t], clean[indices, sent])
        if inspect:
            inspect(t, learner, cue, prob, belief, sent, clean, outcome)
        if rate == 0:
            first = case == 0
            second = case == 1
            assert np.array_equal(prob[:, first], prob[:, second])
            assert np.array_equal(outcome[first], outcome[second])
            assert np.all((clean[first] == clean[second]).sum(-1) == 1)
        segment = np.searchsorted(CUTS, t % BLOCK, side="right") - 1
        summary[b, segment] += score(prob, belief, sent, clean, outcome, kind == 5, different)
        learner.receive(outcome)
        recent[:, 1:] = recent[:, :-1].copy()
        recent[:, 0] = sent
        y = outcome
        changes += different
        if t == 0 or (different.any() and changes.min() <= TICKS[-1]):
            post = learner.w[:, :, :6].sum(-1)
            for i, m in enumerate(TICKS):
                valid = (changes == m) & (different if m else t == 0)
                if not valid.any():
                    continue
                yes = post[:, valid] > 0.95
                no = post[:, valid] < 0.05
                events[i][:, valid, :] = np.stack(
                    (
                        np.ones_like(yes),
                        np.zeros_like(yes, int) + t + 1,
                        yes,
                        no,
                        np.rint(post[:, valid] * 1e6),
                    ),
                    axis=-1,
                )
    assert learner.steps == steps and learner.open is None
    return summary, events


def rows(seeds, rate, counts):
    for b in range(4):
        for j, (lo, hi) in enumerate(zip(CUTS, CUTS[1:])):
            for i, seed in enumerate(seeds):
                for c, kind in enumerate(CASES):
                    source = CASES[SWITCH[b]] if kind == "switch" else kind
                    for a, arm in enumerate(ARMS):
                        row = dict(
                            seed=seed,
                            per1000=rate,
                            world=kind,
                            phase=b + 1,
                            source=source,
                            begin=lo + 1,
                            end=hi,
                            arm=arm,
                        )
                        row.update(zip(FIELDS, counts[b, j, a, i * len(CASES) + c]))
                        yield row


def ticks(seeds, rate, events):
    for i, seed in enumerate(seeds):
        for c, kind in enumerate(CASES[:2]):
            for j, m in enumerate(TICKS):
                for a, arm in enumerate(ARMS):
                    row = dict(seed=seed, per1000=rate, world=kind, deviations=m, arm=arm)
                    row.update(
                        zip(
                            ("observed", "step", "yes", "no", "confidence"),
                            events[j, a, i * len(CASES) + c],
                        )
                    )
                    yield row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    assert 0 <= args.shard < args.parts
    for rate in RATES[args.shard :: args.parts]:
        agg, ev = simulate(SEEDS, rate)
        write(args.out / f"counts-{rate}.csv", rows(SEEDS, rate, agg))
        write(args.out / f"events-{rate}.csv", ticks(SEEDS, rate, ev))
        print(rate, "done", flush=True)
