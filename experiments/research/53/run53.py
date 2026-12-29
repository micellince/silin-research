"""Forecast, choose, execute, then learn. Compare shadow forecasts without fabricated feedback."""

import sys
from argparse import ArgumentParser
from pathlib import Path

from connect53 import OUTPUTS, Forecast, Reader
from world53 import CELLS, PERMS, SHIFT, World, np, rng

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_save import write
finally:
    sys.path.pop(0)

SEEDS = tuple(range(5301, 5325))
CUTS = (0, 1, 16, 64, 1024, 1536, 1537, 1552, 1600, 2560, 3072, 3073, 3088, 3136, 3584, 4096)
KEYS = ("hit", "nll", "would", "goal", "altered", "top", "mass", "blank")
OPTIONS = np.arange(3)


def reference(sensors, truth):
    idx, order = truth
    return 0.7 * sensors[:, idx, order.argsort()] + 0.1


def choose(pr, goal, ranks):
    prob = pr[:, :, goal]
    # Rounding lets identical probabilities share the same tie-breaking policy.
    return (np.round(prob, 12) - ranks * 1e-14).argmax(1)


def simulate(seed, driver="split", cuts=CUTS, probe=None):
    env = World(seed)
    model = Forecast(seed, env.obs)
    read = Reader(model)
    focal = rng(seed, 5).integers(CELLS, size=cuts[-1])
    requested = rng(seed, 6).integers(3, size=cuts[-1])
    ranks = rng(seed, 7).random((cuts[-1], 3)).argsort(-1)
    edits = rng(seed, 8).choice(3, size=cuts[-1], p=(0.75, 0.125, 0.125))
    policy = OUTPUTS.index(driver)
    assert driver != "known"
    found = set(model.components) == set(tuple(np.where(env.assignment == j)[0]) for j in (0, 1))
    for seq, end in enumerate(cuts[1:]):
        start = cuts[seq]
        n = end - start
        counts = np.zeros((len(OUTPUTS), len(KEYS)), np.int64)
        comparisons = np.zeros((4, 2, 3, 3), np.int64)
        for t in range(start, end):
            who = int(1536 <= t < 3072)
            focus = focal[t]
            goal = requested[t]
            pred, sensor, enc = read.propose(env.obs, focus)
            # The evaluation-only reference cannot control the selected action.
            ref = reference(sensor, env.reference(who))
            all_forecasts = np.concatenate((pred, ref[None]))
            plans = choose(all_forecasts, goal, ranks[t])
            plan = plans[policy]
            action = (plan + edits[t]) % 3
            read.commit(plan, action)
            if probe is not None:
                probe(t, model, read, all_forecasts, enc, plans, action)
            pair = enc[:, None] * 3 + env.hidden[:, SHIFT]
            comparisons += np.bincount(
                (np.arange(8).reshape(4, 2, 1) * 9 + pair).ravel(), minlength=72
            ).reshape(4, 2, 3, 3)
            belief = read.match.weights.sum(-1)
            top = env.assignment[belief.argmax()] == who
            amount = belief[env.assignment == who].sum()
            blank = read.match.unknown
            y, response, potential = env.step(action, focus, who)
            actual = all_forecasts[:, action]
            counts[:, 0] += actual.argmax(-1) == response
            counts[:, 1] += np.rint(-np.log(actual[:, response]) * 10**6).astype(int)
            counts[:, 2] += potential[plans] == goal
            counts[policy, 3] += response == goal
            counts[:, 4] += plan != action
            counts[:, 5] += int(top)
            counts[:, 6] += int(round(amount * 1e6))
            counts[:, 7] += int(round(blank * 1e6))
            read.receive(y, focus, response)
        assert comparisons.sum() == n * CELLS * 8
        aligned = comparisons[:, :, OPTIONS, PERMS].sum(-1).max(-1)
        for i, arm in enumerate(OUTPUTS):
            row = dict(seed=seed, driver=driver, arm=arm, begin=start + 1, end=end, found=int(found))
            row.update(zip(KEYS, counts[i]))
            if i != policy:
                row["goal"] = ""
            if i == policy:
                row["alignment"] = " ".join(map(str, aligned.ravel()))
            else:
                row["alignment"] = ""
                for k in ("top", "mass", "blank"):
                    row[k] = ""
            yield row
    assert env.actions == model.w.step == model.d.step == read.match.steps == cuts[-1]
    assert read.pending is None and model.pending is None and np.isfinite(model.w.w).all()


def main(seeds, drivers):
    if not __debug__:
        raise RuntimeError("assertions required")
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    assert 0 <= args.shard < args.parts
    jobs = [(d, s) for d in drivers for s in seeds]
    for d, s in jobs[args.shard :: args.parts]:
        write(args.out / d / (str(s) + ".csv"), simulate(s, d))
        print(d, s, flush=True)


if __name__ == "__main__":
    main(SEEDS, ("split",))
