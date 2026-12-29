"""Independent paired comparisons. One replicate is a common world for two individuals."""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

SEEDS = tuple(range(5401, 5433))
NAMES = ("flat", "pause", "keep")
GAPS = (0, 16, 128, 1024, 4096)
CASES = ("missing", "noise", "personal")
PARTS = {"first": 1, "adapt": 15, "recover": 48}


def validate(root, seeds=SEEDS):
    probes = []
    outcomes = []
    for s in seeds:
        d = read(root / "probes", str(s))
        table = index(d, "world", "arm", "gap", "person")
        assert set(table) == set(product(CASES, NAMES, GAPS, (0, 1)))
        for (w, a, t, p), r in table.items():
            assert r["seed"] == s and r["total"] == 2187
            assert 0 <= r["own"] <= 2187 and 0 <= r["swap"] <= 2187 and 0 <= r["confident"] <= 2187
            assert 0 <= r["different"] == table[w, a, t, 1 - p]["different"] <= 2187
            assert abs(r["own"] - r["swap"]) <= r["different"]
            assert 333333 <= r["strength"] <= 10**6
            if not t:
                assert all(r[k] == table["missing", a, t, p][k] for k in r if k != "world")
        probes.extend(d)
        d = read(root / "outcomes", str(s))
        table = index(d, "world", "arm", "person", "condition", "section")
        assert set(table) == set(product(CASES, NAMES, (0, 1), ("return", "reverse"), PARTS)) | set(
            product(CASES[1:], NAMES, (0, 1), ("gap",), ("last",))
        )
        for (w, a, p, c, t), r in table.items():
            assert r["seed"] == s and r["n"] == (512 if c == "gap" else PARTS[t])
            assert (
                0 <= r["hit"] <= r["n"]
                and 0 <= r["confident"] <= r["n"]
                and 0 <= r["loss"] <= r["n"] * 2302586
            )
            if t == "first":
                assert r["confident"] == table[w, a, p, "return", t]["confident"]
        outcomes.extend(d)
    return probes, outcomes


def evaluate(probes, outcomes):
    tests = {}
    for (world, t, a), v in group(probes, "world", "gap", "arm").items():
        n = total(v, "total")
        d = tests.setdefault(world, {}).setdefault(str(t), {})
        pair = d[a] = {k: pct(total(v, k), n) for k in ("own", "swap", "different", "confident")}
        pair["confidence"] = pct(total(v, "strength"), 10**6 * len(v))
        pair["own_minus_swap"] = difference(
            100 * (total(u, "own") - total(u, "swap")) / total(u, "total")
            for u in group(v, "seed").values()
        )
    observed = {}
    for (world, c, p), v in group(outcomes, "world", "condition", "section").items():
        d = observed.setdefault(world, {}).setdefault(c, {}).setdefault(p, {})
        keyed = group(v, "seed", "arm")
        for (a,), rows in group(v, "arm").items():
            n = total(rows, "n")
            d[a] = dict(
                n=n,
                hit=pct(total(rows, "hit"), n),
                confident=pct(total(rows, "confident"), n),
                nll=round(total(rows, "loss") / n / 1e6, 6),
                minus_flat=difference(
                    100 * (total(part, "hit") - total(keyed[s, "flat"], "hit")) / total(part, "n")
                    for (s,), part in group(rows, "seed").items()
                ),
            )
    return {"probes": tests, "observations": observed}


def check(root):
    from audit_return54 import check_return
    return {**evaluate(*validate(root)), "resumption": check_return(root)}


if __name__ == "__main__":
    cli(check, __file__)
