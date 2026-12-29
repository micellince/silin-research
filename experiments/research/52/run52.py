"""Prequential scoring. Hidden symbols are used in the evaluator only."""

import sys
from argparse import ArgumentParser
from pathlib import Path

from latent52 import CELLS, SHIFT, Future, Scene, np, rng

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_save import write
finally:
    sys.path.pop(0)

SEEDS = tuple(range(5201, 5225))
WORLDS = (1, 3, 6, 0)
CUTS = (0, 1, 16, 128, 512, 1024, 1536, 2048)
MEASURE = ("hit", "literal", "loss", "enc_single", "next_single", "enc_peak", "next_peak", "edited")


def confusion(code, truth):
    offset = np.arange(len(code))[:, None] * 9
    return np.bincount((offset + 3 * code + truth).ravel(), minlength=9 * len(code)).reshape(
        len(code), 3, 3
    )


def one(seed, channels, cuts=CUTS, engine=Future, trace=None):
    env = Scene(seed, channels)
    learner = engine(seed)
    g = rng(seed, 5)
    a = len(learner.arms)
    planned = g.integers(3, size=cuts[-1])
    edit = rng(seed, 6).choice(3, size=cuts[-1], p=(0.75, 0.125, 0.125))
    reorder = rng(seed, 7)
    for b, end in enumerate(cuts[1:]):
        report = np.zeros((a, len(MEASURE)), np.int64)
        aligned = np.zeros((2, a, 3, 3), np.int64)
        for t in range(cuts[b], end):
            # Neither following sensor readings nor hidden values go into predict/commit.
            enc, all_futures, read = learner.predict(env.current)
            plan = planned[t]
            actual = (plan + edit[t]) % 3
            learner.commit(plan, actual)
            code = all_futures[:, actual]
            observation = read[:, actual]
            c1 = confusion(enc, env.hidden[SHIFT])
            y = env.advance(actual)
            c2 = confusion(code, env.hidden)
            if trace is not None:
                trace(t, learner, enc, code, observation, actual, y)
            aligned += np.stack((c1, c2))
            pk1 = c1.sum(2).max(-1)
            pk2 = c2.sum(2).max(-1)
            hit = (observation == y[:, 0]).sum(-1)
            literal = (code == y[:, 0]).sum(-1)
            loss = learner.receive(y, reorder.permutation(CELLS))
            report += np.stack(
                (
                    hit,
                    literal,
                    np.rint(loss * 1e6),
                    pk1 == CELLS,
                    pk2 == CELLS,
                    pk1,
                    pk2,
                    np.full(a, actual != plan),
                ),
                axis=-1,
            ).astype(np.int64)
        for j, arm in enumerate(learner.arms):
            row = dict(seed=seed, sensors=channels, arm=arm, begin=cuts[b] + 1, end=end)
            row.update(zip(MEASURE, report[j]))
            for i, label in enumerate(("enc", "nxt")):
                row[label] = " ".join(map(str, aligned[i, j].ravel())) if channels else ""
            yield row
    assert learner.w.step == learner.d.step == cuts[-1] and learner.pending is None
    assert np.isfinite(learner.w.w).all() and np.isfinite(learner.d.w).all()


def run_main(seeds, worlds, function):
    if not __debug__:
        raise RuntimeError("run without -O")
    p = ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    assert 0 <= args.shard < args.parts
    jobs = [(n, s) for n in worlds for s in seeds]
    for n, s in jobs[args.shard :: args.parts]:
        write(args.out / str(n) / f"{s}.csv", function(s, n))
        print(n, s, flush=True)


if __name__ == "__main__":
    run_main(SEEDS, WORLDS, one)
