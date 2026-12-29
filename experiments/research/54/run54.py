"""Paired histories with the same optimizer, actions, environment, and current query."""

import sys
from argparse import ArgumentParser
from pathlib import Path

from memory54 import CELLS, NAMES, Beliefs, Phys, World, np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_save import write
finally:
    sys.path.pop(0)

SEEDS = tuple(range(5401, 5433))
CASES = ("missing", "noise", "personal")
GAPS = (0, 16, 128, 1024, 4096)
WARM = 1024
LATE = 4096
TOTAL = WARM + LATE + 64
SITES = np.arange(CELLS)
# Same fixed location relationship as 52 and 53, independently computed for the test oracle.
SHIFT = np.roll(np.arange(CELLS).reshape(9, 9, 9), (-1, 1, -1), (0, 1, 2)).ravel()


def random(seed, branch):
    return np.random.default_rng([54, seed, branch])


def inspect(env, belief, options, seed, gap):
    # Simulator-only probes. No observed response, optimizer change or alternate execution here.
    before = [x.copy() for x in vars(belief).values()]
    predicted = belief.forecast(options).reshape(3, 3, 2, CELLS, 3, 3)
    target = env.naming[
        np.arange(2)[:, None, None],
        env.rule[np.arange(2)[:, None, None], np.arange(3), env.hidden[:, SHIFT, None]],
    ]
    ranks = random(seed, 90 + gap).random((CELLS, 3, 3)).argsort(-2)
    policy = (np.round(predicted, 12) - 1e-14 * ranks).argmax(-2)
    correct = target.argsort(-1)
    equal = policy == correct
    exchanged = policy[:, :, ::-1] == correct
    confidence = predicted.max(-2)
    for m, arm in enumerate(NAMES):
        for i, name in enumerate(CASES):
            a = policy[m, i]
            for j in (0, 1):
                yield dict(
                    seed=seed,
                    world=name,
                    arm=arm,
                    gap=gap,
                    person=j,
                    own=equal[m, i, j].sum(),
                    swap=exchanged[m, i, j].sum(),
                    different=(a[j] != a[1 - j]).sum(),
                    confident=(confidence[m, i, j] > 0.50).sum(),
                    strength=round(1e6 * confidence[m, i, j].mean()),
                    total=CELLS * 3,
                )
    for p, v in zip(before, vars(belief).values()):
        np.testing.assert_array_equal(p, v)


def simulate(seed, hook=None):
    env = World(seed)
    physics = Phys(seed, env.obs)
    belief = Beliefs(2)
    planned = random(seed, 0).integers(3, size=TOTAL)
    edits = random(seed, 1).choice(3, size=TOTAL, p=[0.75, 0.125, 0.125])
    focal = random(seed, 2).integers(CELLS, size=TOTAL)
    noise = random(seed, 3).integers(100, size=TOTAL) < 15
    replacements = random(seed, 4).integers(3, size=TOTAL)
    irrelevant = random(seed, 5).integers(3, size=TOTAL)
    probes = []
    record = []
    for t in range(TOTAL):
        gap = t - WARM
        tail = gap - LATE
        if gap == 0:
            belief = belief.repeat(3)
        f = focal[t]
        physics.predict(env.obs)
        if gap in GAPS:
            probes.extend(inspect(env, belief, physics.sensor(SITES), seed, gap))
        if tail == 0:
            belief = belief.repeat(2)
        p = belief.forecast(physics.sensor([f]))[:, :, 0]
        r = (planned[t] + edits[t]) % 3
        physics.commit(planned[t], r)
        if hook:
            hook(t, physics, belief, p, r)
        new, _, _ = env.step(r, f, 0)
        specific = env.naming[np.arange(2), env.hidden[:, f]].copy()
        if noise[t]:
            specific[:] = replacements[t]
        if gap < 0:
            signal = specific
        elif tail < 0:
            signal = np.array([-1, -1, irrelevant[t], irrelevant[t], *specific])
        else:
            signal = np.concatenate((np.tile(specific, 3), np.tile(specific[::-1], 3)))
        if tail >= -512:
            record.append((p[:, :, r].copy(), signal.copy()))
        physics.observe(new)
        belief.observe(new[f], signal)
    assert physics.steps == env.actions == TOTAL
    assert np.array_equal(belief.steps, np.tile([WARM + 64] * 2 + [TOTAL] * 4, 2))
    outcomes = []
    for tag, lo, hi in [
        ("last", 0, 512),
        ("first", 512, 513),
        ("adapt", 513, 528),
        ("recover", 528, 576),
    ]:
        pr = np.stack([r[0] for r in record[lo:hi]])
        signal = np.stack([r[1] for r in record[lo:hi]])
        truth = signal[:, None, :, None]
        loss = -np.log(np.take_along_axis(pr, truth, axis=-1)[..., 0])
        hit = pr.argmax(-1) == signal[:, None, :]
        confident = pr.max(-1) > 0.5
        for m, arm in enumerate(NAMES):
            for i in range(len(signal[0])):
                j = i % 6 // 2
                if tag == "last" and CASES[j] == "missing":
                    continue
                outcomes.append(
                    dict(
                        seed=seed,
                        world=CASES[j],
                        arm=arm,
                        person=i % 2,
                        condition=("gap" if tag == "last" else ("return" if i < 6 else "reverse")),
                        section=tag,
                        n=hi - lo,
                        hit=hit[:, m, i].sum(),
                        confident=confident[:, m, i].sum(),
                        loss=np.rint(loss[:, m, i] * 1e6).sum().astype(int),
                    )
                )
    return probes, outcomes


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    assert 0 <= args.shard < args.parts
    for s in SEEDS[args.shard :: args.parts]:
        a, b = simulate(s)
        write(args.out / "probes" / f"{s}.csv", a)
        write(args.out / "outcomes" / f"{s}.csv", b)
        print(s, flush=True)
