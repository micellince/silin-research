"""Invariants of the three online numerical studies. Run with assertions enabled."""

from copy import deepcopy

from align57 import Aligned, initialize
from binding57 import BITS, EYE, Bind, Loop, np
from run57 import WARM, Input, World, play, warmup
from surprise57 import Extra, Steady


def reject(call, *args):
    try:
        call(*args)
    except (ValueError, RuntimeError):
        return
    raise AssertionError("expected rejection")


def ordering():
    u, w = Input(300), World(300)
    a = Loop(300, w.obs, u.focus[0], Bind("residual"))
    reject(a.execute, 1, 2)
    for t in range(41):
        n = t + 1
        reject(a.suggest, n + 1, u.rank[t])
        w0 = a.network.model.w.w.copy()
        d0 = a.network.model.d.w.copy()
        snapshot = a.network.model.teacher.copy()
        p, _ = a.suggest(n, u.rank[t])
        reject(a.suggest, n, u.rank[t])
        assert a.focus == u.focus[t]
        assert a.q.shape == (3, 36)
        np.testing.assert_allclose(a.q.reshape(3, 12, 3).sum(-1), 1)
        before = a.binding.score.copy()
        prior = a.mapping[p].copy()
        sent = (p + 1) % 3
        reject(a.execute, n, 3)
        a.execute(n, sent)
        reject(a.execute, n, p)
        assert a.done == a.network.steps == a.binding.steps == t and a.actor.steps == n
        for prev, curr in [
            (before, a.binding.score),
            (w0, a.network.model.w.w),
            (d0, a.network.model.d.w),
            (snapshot, a.network.model.teacher),
        ]:
            np.testing.assert_array_equal(prev, curr)
        x, scores = u.outcome(w, t, p, sent)
        bits = u.bits(t, "note", *scores)
        reject(a.receive, n, x, u.focus[t + 1], bits[:-1])
        reject(a.receive, n, x[:-1], u.focus[t + 1], bits)
        reject(a.receive, n + 1, x, u.focus[t + 1], bits)
        diff = a.q[sent] - prior @ a.q
        expected = 0.995 * before + (2.0 * bits - 1)[:, None] * diff
        b = deepcopy(a)
        b.receive(n, x, u.focus[t + 1], ~bits)
        a.receive(n, x, u.focus[t + 1], bits)
        reject(a.receive, n, x, u.focus[t + 1], bits)
        np.testing.assert_allclose(expected, a.binding.score, atol=1e-14)
        assert a.focus == u.focus[t + 1] and np.array_equal(x, a.x)
        assert a.network.steps == a.actor.steps == a.binding.steps == a.done == n
        assert not np.array_equal(w0, a.network.model.w.w)
        np.testing.assert_array_equal(a.network.model.w.w, b.network.model.w.w)
        np.testing.assert_array_equal(a.network.model.d.w, b.network.model.d.w)
        np.testing.assert_array_equal(a.network.model.teacher, b.network.model.teacher)


def symmetry():
    seed = 618
    x, w = Input(seed), World(seed)
    a, links = warmup(seed, x, w)
    # The two unknown bits are equivalent up to renaming. Relabel only the scorer,
    # keeping the bit in the same slot with the same noise draw.
    other = deepcopy(x)
    other.a, other.b = other.b, other.a
    other.target, other.other = other.other, other.target
    histories = []
    for u in (x, other):
        b = deepcopy(a)
        b.binding = deepcopy(links["dual", "residual"])
        history = []
        row = next(play(seed, u, deepcopy(w), b, "dual", "residual", (0, 72), history))
        histories.append((row, history))
    (r, h), (z, hh) = histories
    assert r["goal"] == z["other"] and r["other"] == z["goal"]
    assert r["match"] == z["foil"] and r["foil"] == z["match"]
    assert h == hh
    # Re-run the entire random prefix independently with exchanged roles.
    c, more = warmup(seed, other, World(seed), ("dual",), ("residual",))
    np.testing.assert_array_equal(more["dual", "residual"].score, links["dual", "residual"].score)
    np.testing.assert_array_equal(c.network.model.w.w, a.network.model.w.w)

    for mode in ("raw", "residual"):
        b = Bind(mode)
        perm = np.arange(BITS)[::-1]
        b.score[:] = -links["note", mode].score[perm]
        bit, col = b.choice()
        j, k = links["note", mode].choice()
        assert perm[bit] == j and col == k


def alignment():
    s = 336
    u = Input(s)
    a = initialize(s, u, World(s))
    old, _ = warmup(s, u, World(s), ("note",), ("residual",))
    assert np.array_equal(old.binding.score, a["base"].binding.score)
    for m in a:
        assert np.array_equal(old.x, a[m].x)
        assert np.array_equal(old.actor.table, a[m].actor.table)
        assert a[m].network.model.w.step == WARM
    b = a["brief"].network.model
    c = a["always"].network.model
    np.testing.assert_array_equal(b.teacher, c.teacher)
    np.testing.assert_array_equal(a["brief"].binding.score, a["always"].binding.score)
    # At exactly step 512 both start with equal weights, yet the extra target is gone.
    target = b.targets(old.x, None)
    extra = c.targets(old.x, None)
    np.testing.assert_allclose(extra, 0.75 * target + 0.25 * EYE[old.x[:, c.reference].T])
    assert not np.array_equal(extra, target)
    reject(Aligned, s, a["base"].network, "base")


def surprises():
    s = 337
    p, q, r = (Steady(s, t) for t in (0, 2, 20))
    assert not p.skip.any() and (q.skip <= r.skip).all()
    z = Extra("exact", 0)
    x = np.arange(108).reshape(3, 36) / 108
    for k in range(3):
        z.learn(np.ones(BITS), x, np.ones(3) / 3, k, np.zeros(12, int), k)
        assert z.choice() == (-1, -1)
    assert not z.score.any()
    observed = Extra("observed", 0)
    digits = np.arange(12) % 3
    observed.learn(np.ones(BITS), x, EYE[1], 1, digits, 1)
    np.testing.assert_allclose(observed.score[0], EYE[digits].ravel() - x[1])


def moving():
    from return57 import History
    from split57 import Split, Switch

    seed = 1815
    stable, moved = Switch(seed, "stable"), Switch(seed, "moved")
    same = deepcopy(stable)
    w = World(seed)
    for t in (WARM - 1, WARM, WARM + 1023, WARM + 1024, WARM + 2047, WARM + 2048):
        s0 = stable.bits(t, "note", True, False, False) ^ stable.flip
        s1 = moved.bits(t, "note", True, False, False) ^ moved.flip
        assert s1[moved.target_bit(t)] == s0[stable.a]
        if WARM + 1024 <= t < WARM + 2048:
            assert moved.target_bit(t) == moved.temp
            s1[moved.a], s1[moved.temp] = s1[moved.temp], s1[moved.a]
        np.testing.assert_array_equal(s0, s1)
        # Use the identical physical event, independently score the A and B conditions.
        x, (aa, bb, note) = stable.outcome(deepcopy(w), t, 1, 2)
        y, (met, _, other_note) = Input.outcome(same, w, t, 1, 2)
        assert not (aa and bb)
        assert met == (bb if WARM + 1024 <= t < WARM + 2048 else aa)
        assert note == other_note and np.array_equal(x, y)
    # The first centered observation cannot use the just-arrived measurement in its mean.
    hist = History("history")
    q = np.full((3, 36), 1 / 3)
    values = np.arange(12) % 3
    hist.learn(np.ones(BITS), q, EYE[0], 0, values, 0)
    np.testing.assert_allclose(hist.score[0], EYE[values].ravel() - 1 / 3)
    assert hist.readings.sum() == 12
    split = Split("locked")
    for t in range(WARM + 18):
        split.learn(np.ones(BITS), q, EYE[0], 0, values, 0)
        if t == WARM - 1:
            locked = split.choice()
            split.score[:] = 0
            split.score[4, 14] = 1e6
    assert split.choice()[0] == locked[0] and split.choice()[1] // 3 == locked[1] // 3
    np.testing.assert_allclose(split.mass.sum((2, 3)), 1.0)


def direction():
    from sign57 import Direction, Sign

    original, reverse = Sign(340, "steady"), Sign(340, "reverse")
    for t in (3, WARM + 1023, WARM + 1024, WARM + 2047, WARM + 2048):
        v = original.bits(t, "note", False, True, True)
        w = reverse.bits(t, "note", False, True, True)
        mask = np.zeros(BITS, bool)
        mask[original.a] = WARM + 1024 <= t < WARM + 2048
        np.testing.assert_array_equal(v ^ w, mask)
    d = Direction()
    g = np.random.default_rng(387)
    y = g.random(d.mass.shape)
    y /= y.sum((2, 3), keepdims=True)
    d.mass = 0.99 * y
    d.spread()
    np.testing.assert_allclose(d.mass.sum(2), y.sum(2))
    np.testing.assert_allclose(d.mass, 0.99 * y + 0.01 * y.sum(2, keepdims=True) / 3)


def example_replay():
    import csv
    from pathlib import Path

    from example57 import example

    home = Path(__file__).parent
    with (home / "example.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    data = list(example())
    assert [{k: str(v) for k, v in r.items()} for r in data] == rows
    assert [r["step"] for r in data] == list(range(2048, 2081))
    if (home / "results/probe/6101.csv").exists():
        with (home / "results/probe/6101.csv").open(encoding="utf-8", newline="") as f:
            group = next(
                row
                for row in csv.DictReader(f)
                if row["arm"] == "split" and row["case"] == "stable" and row["begin"] == "2049"
            )
        assert sum(r["hit"] for r in data[1:]) == int(group["goal"])
        assert sum(r["other"] for r in data[1:]) == int(group["other"])
        assert sum(r["held_plan"] != r["plan"] for r in data[1:]) == int(group["changed1"])


if __name__ == "__main__":
    assert __debug__
    ordering()
    symmetry()
    alignment()
    surprises()
    moving()
    direction()
    example_replay()
    print(
        "Order, role exchange, alignment, zero variation, moving, direction and replay checks passed"
    )
