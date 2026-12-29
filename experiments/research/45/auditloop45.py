"""Read the extra CSVs and verify the discrete optimizer, recurrence and counts without torch."""

from collections import Counter, defaultdict
from itertools import product
from math import prod


def orbit():
    """On each length-nine diagonal, a translation is one step on the ring."""
    hist = Counter()
    neighborhood = list(product((-1, 0, 1), repeat=3))
    paths = Counter(tuple(a + b for a, b in zip(x, y)) for x, y in product(neighborhood, repeat=2))
    for offset, n in paths.items():
        assert n == prod(3 - abs(i) for i in offset)
        hist[str(n)] += 1
    assert len(paths) == 125 and hist["1"] == 8
    # Trace a basis impulse in either of the two initial snapshots.
    one = (1,) + (0,) * 8
    zero = (0,) * 9

    def step(first, second):
        combined = tuple((x + y) % 3 for x, y in zip(first, second))
        return second, combined[1:] + combined[:1]

    initial = ((one, zero), (zero, one))
    pair = initial
    impulse = []
    for i in range(1, 73):
        pair = tuple(step(a, b) for a, b in pair)
        for a, b in pair:
            assert any(a + b)
        impulse.append([sum(v != 0 for v in b) for a, b in pair])
        if i == 36:
            assert pair == tuple(
                tuple(tuple((-v) % 3 for v in arr) for arr in state) for state in initial
            )
        assert (pair == initial) == (i == 72)
    return dict(
        period=72, reachable=len(paths), path_histogram=dict(hist), rings=729 // 9, impulses=impulse
    )


def check_solver(record):
    """Try every table from scratch, using only the stored frequency counts."""
    signal = "NZP"
    inside = record["plan_in"]
    outside = record["plan_out"]
    sizes = 18 if record["task"] == "return" else 9
    assert len(inside) == sizes and len(outside) == 6
    assert record["actual_in"] == inside and record["actual_out"] == outside
    assert int(record["rank_inner"]) == sizes and int(record["rank_outer"]) == 6
    counts = [int(v) for v in record["observations"].split()]
    assert len(counts) == 6 * sizes and min(counts) >= 0 and sum(counts) == 5832
    # Check what was observed against the arithmetic, including query order.
    for group in range(sizes):
        a, b = divmod(group // (2 if sizes == 18 else 1), 3)
        for q in (0, 1):
            offset = group * 6 + q * 3
            row = counts[offset : offset + 3]
            if sizes == 18 and group % 2 != q:
                assert not any(row)
                continue
            answer = {
                "move": a,
                "sum": (a + b - 1) % 3,
                "late": (a if q else b),
                "return": (a if q else b),
            }[record["task"]]
            assert row[answer] == sum(row) > 0
    # Each outside row promises two responses, one per query.
    groups = [
        [counts[i + v] + counts[i + 3 + w] for v, w in product(range(3), repeat=2)]
        for i in range(0, len(counts), 6)
    ]
    scores = [sum(max(g[a], g[b], g[c]) for g in groups) for a, b, c in product(range(9), repeat=3)]
    best = max(scores)
    decoded = [signal.index(z) for z in outside]
    achieved = sum(
        counts[g * 6 + q * 3 + decoded[2 * signal.index(z) + q]]
        for g, z in enumerate(inside)
        for q in (0, 1)
    )
    assert scores.count(best) == int(record["ties"])
    assert achieved == int(record["fitted"]) == best == int(record["best"])
    return best


def check_all(folder, models, read, tally):
    types = ("move", "sum", "late", "return")
    seeds = tuple(range(4501, 4533))
    alphabet = "NZP"
    corners = tuple(product((-1, 1), repeat=3))
    span = tuple(product(range(-2, 3), repeat=3))
    signals = tuple(product(range(-1, 2), range(-1, 2), (1, -1)))
    fit = {}
    for r in read(folder / "logic-fit.csv"):
        k = int(r["seed"]), r["task"]
        assert k not in fit
        d = corners[(k[0] - 4501) % 8]
        assert tuple(2 * v for v in d) == span[int(r["route"])]
        check_solver(r)
        fit[k] = r
    expected = set(product(seeds, types))
    assert set(fit) == expected
    truth = defaultdict(list)
    whole = defaultdict(list)
    for name, table in [("truth", truth), ("whole", whole)]:
        for r in read(folder / f"logic-{name}.csv"):
            assert r["mode"] == "found"
            table[int(r["seed"]), r["task"]].append(r)
        assert set(table) == expected
    stats = {}
    for task in types:
        scores = Counter()
        for seed in seeds:
            k = seed, task
            record = fit[k]
            pred = bridge = ""
            for a, b, q in signals:
                gi = (1 + a) * 3 + 1 + b
                bit = int(q > 0)
                z = record["actual_in"][gi * 2 + bit if task == "return" else gi]
                bridge += z
                pred += record["actual_out"][2 * alphabet.index(z) + bit]
            assert all(
                r["prediction"] == r["only"] == pred and r["bridge"] == bridge for r in truth[k]
            )
            s = tally(truth[k], task)
            assert s["hits"] == (324 if task == "late" else 486)
            scores.update(s)
            scores["training_hits"] += int(record["best"])
            frames = whole[k]
            assert len(frames) == 16 and {int(v["frame"]) for v in frames} == set(range(16))
            for f in frames:
                assert sum(int(f["d" + str(i)]) for i in range(3)) == 729
                assert all(0 <= int(f[x]) <= 729 for x in ("correct", "early", "changed", "z_changed"))
                scores["full_hits"] += int(f["correct"])
                scores["full_perfect"] += int(f["correct"] == "729")
        stats[task] = dict(scores)
    roll = defaultdict(dict)
    for r in read(folder / "loop.csv"):
        key = (r["mode"] + "_" + r["method"], int(r["seed"]))
        i = int(r["step"])
        assert i not in roll[key]
        roll[key][i] = tuple(int(r[v]) for v in ("fresh", "free", "previous"))
    modes = [
        a + "_" + b for a, b in product(("given", "learn", "found"), ("straight", "marginal"))
    ] + ["found_finite"]
    assert set(roll) == set(product(modes, seeds))
    loops = {}
    for mode in modes:
        series = [[0, 0] for _ in range(72)]
        complete, at_end, first_errors = [], [], []
        for seed in seeds:
            track = roll[mode, seed]
            assert set(track) == set(range(1, 73))
            previous = previous2 = 729
            first = 0
            for i in range(1, 73):
                fresh, free, old = track[i]
                assert old == previous and 0 <= fresh <= 729 and 0 <= free <= 729
                if previous2 == previous == 729:
                    assert fresh == free
                series[i - 1][0] += fresh
                series[i - 1][1] += free
                if free < 729 and first == 0:
                    first = i
                previous2, previous = previous, free
            if previous2 == previous == 729:
                at_end.append(seed)
            if first == 0:
                complete.append(seed)
            first_errors.append(first)
            if mode != "found_finite":
                route, training = mode.split("_")
                if models[seed, route, training, "sum"]["perfect"]:
                    assert first == 0
        loops[mode] = dict(
            complete=complete,
            at_end=at_end,
            first_errors=first_errors,
            per_step=series,
            fresh_hits=sum(v[0] for v in series),
            free_hits=sum(v[1] for v in series),
            total=32 * 729 * 72,
        )
    return dict(geometry=orbit(), finite=stats, loop=loops)
