"""Recompute pre-execution predictions, post-execution forecasts and actual goals."""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

SEEDS = tuple(range(5501, 5533))
CASES = ("rotate", "merge", "unrelated", "stable")
ARMS = ("plan", "sent", "rows", "routes")
WINDOWS = {
    1: 1,
    2: 16,
    17: 64,
    65: 512,
    513: 1024,
    1025: 1025,
    1026: 1040,
    1041: 1088,
    1089: 1536,
    1537: 2048,
}


def validate(root, seeds=SEEDS):
    rows = []
    for s in seeds:
        data = read(root / "run", str(s))
        d = index(data, "case", "arm", "begin")
        assert set(d) == set(product(CASES, ARMS, WINDOWS))
        transitions = {k: [set() for _ in range(3)] for k in ("rotate", "merge")}
        for (k, a, b), r in d.items():
            n = r["n"] = WINDOWS[b] + 1 - b
            assert r["seed"] == s and r["end"] == WINDOWS[b]
            e = [int(z) for z in r["edges"].split()]
            assert len(e) == 9 and sum(e) == n and min(e) >= 0
            assert n - sum(e[::4]) == r["edited"]
            assert all(0 <= r[z] <= n for z in ("hit_prior", "hit_sent", "goal", "edited"))
            assert all(0 <= r[z] <= n * 2302586 for z in ("nll_prior", "nll_sent"))
            if k == "stable" or b > 1024:
                assert r["edited"] == 0
            elif k in transitions:
                for i, c in enumerate(e):
                    if c:
                        transitions[k][i // 3].add(i % 3)
            if a == "plan" or (a == "sent" and not r["edited"]):
                assert r["hit_prior"] == r["hit_sent"] and r["nll_prior"] == r["nll_sent"]
            if k == "unrelated" and b <= 1024:
                base = d[k, "sent", b]
                e0 = [int(z) for z in base["edges"].split()]
                assert all(sum(e[i::3]) == sum(e0[i::3]) for i in range(3))
                assert r["goal"] == base["goal"]
                if a != "plan":
                    assert r["hit_sent"] == base["hit_sent"]
        for k, values in transitions.items():
            assert all(len(v) == 1 for v in values)
            if k == "rotate":
                assert all(i not in v for i, v in enumerate(values)) and len(set.union(*values)) == 3
            else:
                assert sum(i not in v for i, v in enumerate(values)) == 1
        rows.extend(data)
    return rows


def compute(data):
    out = {}
    for (kind,), rows in group(data, "case").items():
        by = out[kind] = {}
        for begin, end in list(WINDOWS.items()) + [(1, 1024), (1025, 2048)]:
            part = [r for r in rows if r["begin"] >= begin and r["end"] <= end]
            g = group(part, "arm", "seed")
            res = by[f"{begin}-{end}"] = {}
            for (arm,), v in group(part, "arm").items():
                n = total(v, "n")
                a = res[arm] = dict(steps=n)
                for key in ("goal", "hit_prior", "hit_sent", "edited"):
                    a[key] = pct(total(v, key), n)
                for key in ("nll_prior", "nll_sent"):
                    a[key] = round(total(v, key) / n / 1e6, 7)
                for x in ("rows", "routes"):
                    a[x + "_minus_goal"] = difference(
                        100 * (total(g[x, s], "goal") - total(t, "goal")) / total(t, "n")
                        for (s,), t in group(v, "seed").items()
                    )
    return out


def check(root):
    from audit_maps55 import check_maps

    return dict(online=compute(validate(root)), maps=check_maps(root))


if __name__ == "__main__":
    cli(check, __file__)
