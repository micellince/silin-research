"""Compute all reports from disjoint time bins and three-by-three confusion counts."""

import sys
from itertools import permutations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

SEEDS = tuple(range(5201, 5225))
ARMS = ("frozen", "plain", "sharp", "balance", "even", "wrong", "scramble", "direct")
SIZE = 729
CUT = {1: 1, 2: 16, 17: 128, 129: 512, 513: 1024, 1025: 1536, 1537: 2048}
ORDERS = list(permutations(range(3)))


def best(values):
    return max(sum(values[j * 3 + p[j]] for j in range(3)) for p in ORDERS)


def parse(c, n):
    v = [int(s) for s in c.split()]
    assert len(v) == 9 and min(v) >= 0 and sum(v) == n
    return v


def validate(root, c):
    rows = []
    for s in SEEDS:
        data = read(root / str(c), str(s))
        d = index(data, "arm", "begin")
        assert set(d) == set(product(ARMS, CUT))
        for (a, b), r in d.items():
            assert r["seed"] == s and r["sensors"] == c and r["end"] == CUT[b]
            t = r["steps"] = CUT[b] - b + 1
            n = SIZE * t
            assert 0 <= r["hit"] <= n and 0 <= r["literal"] <= n and 0 <= r["loss"] <= 70 * 10**6 * t
            assert 0 <= r["edited"] == d["balance", b]["edited"] <= t
            if b == 1:
                assert r["hit"] == d["plain", 1]["hit"]
            for field in ("enc", "next"):
                one = r[field + "_single"]
                assert 0 <= one <= t
                assert one * SIZE + (t - one) * 243 <= r[field + "_peak"] <= n - (t - one)
            for key in ("enc", "nxt"):
                if c:
                    r[key] = parse(r[key], n)
                else:
                    assert not r[key]
        for (a, b), r in d.items():
            if c:
                for key in ("enc", "nxt"):
                    assert [sum(r[key][i::3]) for i in range(3)] == [
                        sum(d["plain", b][key][i::3]) for i in range(3)
                    ]
            if b == 1:
                assert r["literal"] == d["balance", 1]["literal"]
        rows.extend(data)
    return rows


def score(v):
    t = total(v, "steps")
    out = dict(
        steps=t,
        readout=pct(total(v, "hit"), t * SIZE),
        literal=pct(total(v, "literal"), t * SIZE),
        objective=round(total(v, "loss") / (t * 10**6), 6),
    )
    for k in ("enc", "next"):
        out[k + "_one"] = pct(total(v, k + "_single"), t)
        out[k + "_peak"] = pct(total(v, k + "_peak"), t * SIZE)
    if v[0]["sensors"]:
        for k in ("enc", "nxt"):
            out[k + "_aligned"] = pct(
                sum(
                    best([sum(u) for u in zip(*(r[k] for r in rows))])
                    for rows in group(v, "seed").values()
                ),
                t * SIZE,
            )
    return out


def calculate(rows):
    ans = {}
    for tag, part in [
        ("early", [r for r in rows if r["end"] <= 128]),
        ("mid", [r for r in rows if 129 <= r["begin"] < 1537]),
        ("late", [r for r in rows if r["begin"] == 1537]),
    ]:
        d = ans[tag] = {}
        values = group(part, "arm", "seed")
        for (a,), v in group(part, "arm").items():
            rec = d[a] = score(v)
            acc = [
                100 * total(values[a, s], "hit") / (SIZE * total(values[a, s], "steps")) for s in SEEDS
            ]
            rec["below50"] = sum(z < 50 for z in acc)
            rec["halves"] = [round(sum(h) / len(h), 5) for h in (acc[:12], acc[12:])]
            rec["balance_minus_this"] = difference(
                100
                * (total(values["balance", s], "hit") - total(values[a, s], "hit"))
                / (SIZE * total(values[a, s], "steps"))
                for s in SEEDS
            )
    return ans


def check(root):
    from audit_skew52 import check_skew
    return {**{str(c): calculate(validate(root, c)) for c in (1, 3, 6, 0)}, "skew": check_skew(root)}


if __name__ == "__main__":
    cli(check, __file__)
