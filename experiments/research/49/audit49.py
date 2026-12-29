"""Recompute actual, latent and transfer results. Standard library only."""

import sys
from itertools import permutations, product
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

WORLDS = ("field", "code", "both", "independent")
ARMS = ("marginal", "one", "sample", "straight", "planned", "frozen", "direct")
MODES = ("live", "matched")
SEEDS = tuple(range(4901, 4925))
WINDOWS = {1: 1, 2: 16, 17: 64, 65: 128, 129: 1744, 1745: 2000}
PERM = tuple(permutations(range(3)))
S = 729


def best(v):
    counts = [sum(row) for row in zip(*(r["codes"] for r in v))]
    assert len(counts) == 9
    return max(sum(counts[3 * i + j] for i, j in enumerate(p)) for p in PERM)


def scores(v):
    n = total(v, "count")
    record = dict(frames=n, actual=pct(total(v, "actual"), n * S), point=pct(total(v, "point"), n))
    if v[0]["mode"] == "live":
        record.update(goal=pct(total(v, "goal"), n))
    if v[0]["clean"] != "":
        record.update(clean=pct(total(v, "clean"), n * S))
    if v[0]["codes"] != "":
        record.update(aligned=pct(sum(best(x) for x in group(v, "seed").values()), n * S))
    if v[0]["unique"] != "":
        un = total(v, "unique")
        record.update(once=pct(un, n * S), hit_once=pct(total(v, "unique_hit"), un) if un else None)
    return record


def validate(root, world, seeds):
    rows = []
    for s in seeds:
        cells = read(root / world, str(s))
        for r in cells:
            if r["codes"] != "":
                r["codes"] = [int(x) for x in r["codes"].split()]
        d = index(cells, "arm", "mode", "phase", "begin")
        assert set(d) == set(product(ARMS, MODES, (1, 2, 3), WINDOWS))
        for (a, m, p, b), r in d.items():
            n = r["count"]
            assert (
                r["world"] == world
                and r["seed"] == s
                and r["end"] == WINDOWS[b]
                and n == WINDOWS[b] - b + 1
            )
            assert 0 <= r["point"] <= n and 0 <= r["actual"] - r["point"] <= n * (S - 1)
            if world == "independent":
                assert r["clean"] == ""
            else:
                assert 0 <= r["clean"] <= n * S
            ref = d["marginal", "live", p, b]
            assert 0 <= r["edited"] == ref["edited"] <= n
            if a == "marginal" and m == "matched":
                assert all(
                    ref[k] == r[k] for k in r if k not in ("mode", "goal", "unique", "unique_hit")
                )
            if m == "matched":
                assert r["goal"] == ""
            else:
                assert 0 <= r["goal"] <= n
            if world == "independent" or a == "direct":
                assert r["codes"] == ""
            else:
                assert len(r["codes"]) == 9 and sum(r["codes"]) == n * S and min(r["codes"]) >= 0
            if a == "marginal" and m == "live":
                assert 0 <= r["unique_hit"] <= r["unique"] <= n * S
                assert 0 <= r["actual"] - r["unique_hit"] <= n * S - r["unique"]
            else:
                assert r["unique"] == r["unique_hit"] == ""
            if p == b == 1 and a != "direct":
                assert ref["actual"] == r["actual"]
        rows.extend(cells)
    return rows


def calculate(rows, seeds):
    result = {}
    for (m, p), run in group(rows, "mode", "phase").items():
        out = result.setdefault(m, {})[str(p)] = {}
        for key, selected in [
            ("early", [r for r in run if r["end"] <= 128]),
            ("late", [r for r in run if r["begin"] == 1745]),
        ]:
            here = out[key] = {}
            amounts = {}
            for (a,), v in group(selected, "arm").items():
                record = here[a] = scores(v)
                values = {
                    s: total(u, "actual") / (S * total(u, "count"))
                    for (s,), u in group(v, "seed").items()
                }
                assert set(values) == set(seeds)
                midpoint = seeds[len(seeds) // 2]
                record["median"] = round(100 * median(values.values()), 5)
                record["below80"] = sum(x < 0.8 for x in values.values())
                record["halves"] = [
                    pct(total(h, "actual"), total(h, "count") * S)
                    for h in [
                        [r for r in v if (r["seed"] < midpoint) == flag] for flag in (True, False)
                    ]
                ]
                amounts[a] = values
            for a in ARMS[1:]:
                here[a]["marginal_minus_this"] = difference(
                    100 * (amounts["marginal"][s] - amounts[a][s]) for s in seeds
                )
    return result


def check(root):
    results = {}
    first = None
    for kind in WORLDS:
        rows = validate(root, kind, SEEDS)
        if kind == "field":
            first = [r for r in rows if r["phase"] == 1]
        if kind in ("code", "both"):
            other = [r for r in rows if r["phase"] == 1]
            assert len(first) == len(other)
            assert all(
                all(x[k] == y[k] for k in x if k not in ("world", "unique", "unique_hit"))
                for x, y in zip(first, other)
            )
        results[kind] = calculate(rows, SEEDS)
    from audit_adapt49 import check_adapt
    from audit_trust49 import check as check_trust

    results["adapt"] = check_adapt(root)
    results["trust"] = check_trust(root)
    return results


if __name__ == "__main__":
    cli(check, __file__)
