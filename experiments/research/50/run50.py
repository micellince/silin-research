"""All readers receive the same observed trajectory. Only the evidence count changes."""

import sys
from argparse import ArgumentParser
from pathlib import Path

from evidence50 import (
    BLOCKS,
    CELLS,
    COUNTS,
    GROUPS,
    SEEDS,
    TAGS,
    Credence,
    Pair,
    cases,
    choose,
    neighbors,
    np,
    response,
    rng,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_save import write
finally:
    sys.path.pop(0)

PARTS = ("first", "2-4", "5-16", "rest")
DRIVER = (GROUPS.index("sources"), list(COUNTS).index(9))


def simulate(seed, net, kind, steps=None, probe=None, factory=Credence):
    w, d = cases(seed)
    g = rng(seed, 100)
    widths = g.integers(160, 353, size=BLOCKS)
    total = int(widths.sum()) if steps is None else steps
    labels = np.repeat(np.arange(BLOCKS), widths)[:total] % 2
    moment = np.concatenate([np.arange(t) for t in widths])[:total]
    u = g.integers(3, size=CELLS)
    focal = g.integers(CELLS, size=total)
    targets = g.integers(3, size=total)
    ranks = g.random((total, 3)).argsort(-1)
    edits = g.choice([0, 1, 2], p=[0.75, 0.125, 0.125], size=total)
    in_range = np.repeat(np.arange(BLOCKS), widths)[:total] // 8 == 1
    pulse = (rng(seed, 101).random(total) < 0.05) & (
        (kind == "coherent") | (in_range & (kind == "intermittent"))
    )
    previous = np.zeros_like(pulse)
    previous[2:] = pulse[1:-1] & ~pulse[2:] & ~pulse[:-2] & (moment[2:] >= 2)
    learner = factory()
    shape = (total, len(GROUPS), len(COUNTS))
    records = {k: np.empty(shape, dtype=np.int16) for k in ("chosen", "actual")}
    trajectory = np.empty((total, 5), np.int16)
    for i in range(total):
        # Predictions and driver decision precede the application of the environment.
        who = learner.predict()
        x = neighbors(u)
        table = net.forecast(x)
        suggested = choose(table[who[DRIVER], :, focal[i]], targets[i], ranks[i])
        r = (suggested + edits[i]) % 3
        pred = table[:, r]
        effect = int(labels[i]) ^ int(pulse[i])
        clean = response(x, r, d[effect], w[effect])[1]
        arrived = np.where(g.random(CELLS) < 0.15, g.integers(3, size=CELLS), clean)
        # One random ordering of source IDs. The scan for each condition reads only its own prefix.
        valid = (pred == arrived).astype(np.int8)
        evidence = (valid[1] - valid[0])[g.permutation(CELLS)]
        records["chosen"][i] = who
        records["actual"][i] = valid.sum(1)[who]
        trajectory[i] = (targets[i], suggested, r, arrived[focal[i]], who[DRIVER])
        if probe is not None:
            probe(i, who, u, r, pred, arrived, evidence)
        learner.update(evidence)
        u = arrived
    wrong = records["chosen"] != labels[:, None, None]
    records["mistakes"] = wrong
    records["bad_after"] = wrong & previous[:, None, None]
    records["switched"] = (records["chosen"] != np.roll(records["chosen"], 1, axis=0)) & (
        moment[:, None, None] > 0
    )
    return widths, records, pulse, previous, trajectory


def rows(seed, kind, final, log):
    widths, records, pulse, previous, trajectory = log
    start = 0
    for block, width in enumerate(widths):
        for part, (lo, hi) in zip(PARTS, ((0, 1), (1, 4), (4, 16), (16, width))):
            cut = slice(start + lo, start + hi)
            counts = {k: v[cut].sum(0) for k, v in records.items()}
            for a, name in enumerate(GROUPS):
                for j, m in enumerate(COUNTS):
                    record = dict(
                        seed=seed,
                        world=kind,
                        block=block + 1,
                        part=part,
                        arm=name,
                        sources=m,
                        steps=hi - lo,
                        pulses=pulse[cut].sum(),
                        after=previous[cut].sum(),
                        train_a=final[0],
                        train_b=final[1],
                    )
                    record.update({k: v[a, j] for k, v in counts.items()})
                    record["goals"] = (
                        int((trajectory[cut, 0] == trajectory[cut, 3]).sum())
                        if (a, j) == DRIVER
                        else ""
                    )
                    yield record
        start += width
    assert start == len(pulse)


def process(seed, out):
    model = Pair(seed)
    final = model.train(seed)
    for kind in TAGS:
        data = simulate(seed, model, kind)
        write(out / kind / (str(seed) + ".csv"), rows(seed, kind, final, data))
    print(seed, "finished", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    assert 0 <= args.shard < args.parts
    for s in SEEDS[args.shard :: args.parts]:
        process(s, args.out)
