"""Recompute counts, including the pair of worlds that initially cannot be separated."""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

ARMS = ("pooled", "sources", "drift", "limit", "shared")
SOURCES = (1, 3, 9, 27, 81, 729)
SEEDS = tuple(range(5033, 5065))
KINDS = ("independent", "coherent", "intermittent")
PARTS = ("2-4", "rest")


def stats(rows):
    n = total(rows, "steps")
    return dict(
        count=n, wrong=pct(total(rows, "mistakes"), n), actual=pct(total(rows, "actual"), 729 * n)
    )


def extra(root, seeds=SEEDS):
    rows = []
    fork = []
    for seed in seeds:
        f = read(root / "fork", str(seed))
        assert set(index(f, "arm", "sources", "length", "wait")) == set(
            product(ARMS, SOURCES, (1, 2, 4, 8), (0, 1, 2, 5))
        )
        for r in f:
            assert r["seed"] == seed and {r["short_correct"], r["long_correct"]} <= {0, 1}
            if not r["wait"]:
                assert r["short_correct"] + r["long_correct"] == 1
        fork.extend(f)
        data = read(root / "uncertain", str(seed))
        d = index(data, "kind", "tier", "part", "arm", "sources")
        assert set(d) == set(product(KINDS, (1, 2, 3), PARTS, ARMS, SOURCES))
        for (kind, tier, part, arm, n), r in d.items():
            t = r["steps"]
            assert r["seed"] == seed and 0 <= r["mistakes"] <= t and 0 <= r["actual"] <= 729 * t
            assert 0 <= r["bad_after"] <= r["after"] and r["bad_after"] <= r["mistakes"]
            assert all(
                r[k] == d[kind, tier, part, "sources", 9][k] for k in ("steps", "pulses", "after")
            )
            assert t == d["independent", tier, part, arm, n]["steps"]
            if part == "2-4":
                assert t == 3 * (7 if tier == 1 else 8)
            if kind == "intermittent" and tier == 1:
                assert all(r[k] == d["independent", tier, part, arm, n][k] for k in r if k != "kind")
            if kind == "independent" or (kind == "intermittent" and tier != 2):
                assert not r["pulses"]
        rows.extend(data)
    out = {}
    for (kind, part, m), sl in group(rows, "kind", "part", "sources").items():
        report = out.setdefault(kind, {}).setdefault(part, {}).setdefault(str(m), {})
        for (arm,), v in group(sl, "arm").items():
            record = report[arm] = stats(v)
            record["periods"] = [stats(t)["wrong"] for _, t in sorted(group(v, "tier").items())]
        by_seed = group(sl, "arm", "seed")
        report["difference"] = {}
        for a, b in [("drift", "sources"), ("drift", "limit"), ("drift", "pooled")]:
            report["difference"][a + "-" + b] = difference(
                100
                * (total(by_seed[a, s], "mistakes") - total(by_seed[b, s], "mistakes"))
                / total(by_seed[b, s], "steps")
                for s in seeds
            )
    out["fork"] = {}
    for (arm, n), v in group(fork, "arm", "sources").items():
        entry = out["fork"].setdefault(arm, {}).setdefault(str(n), {})
        for (length, wait), seg in group(v, "length", "wait").items():
            left = total(seg, "short_correct")
            right = total(seg, "long_correct")
            entry.setdefault(str(length), {})[str(wait)] = dict(
                short=left, long=right, balanced=pct(left + right, 2 * len(seg))
            )
    return out
