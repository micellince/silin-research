"""Independent checks for majority and minority subsets."""

from itertools import product

from audit52 import CUT, SIZE, difference, group, index, pct, read, total

SEEDS = tuple(range(5225, 5249))
WORLDS = ("symmetric", "rotating", "fixed_even", "fixed_rare")
ARMS = ("plain", "sharp", "balance", "slow", "half", "hybrid", "direct")


def validate(root, k):
    out = []
    for s in SEEDS:
        data = read(root / "skew" / k, str(s))
        table = index(data, "arm", "begin")
        assert set(table) == set(product(ARMS, CUT))
        for (a, b), r in table.items():
            assert r["world"] == k and r["seed"] == s and r["end"] == CUT[b]
            n = r["steps"] = CUT[b] - b + 1
            ref = table["plain", b]
            assert r["n_major"] + r["n_minor"] == SIZE * n
            for part in ("major", "minor"):
                assert 0 <= r["hit_" + part] <= r["n_" + part] == ref["n_" + part]
                if b == 1:
                    assert r["hit_" + part] == ref["hit_" + part]
            assert 0 <= r["edited"] == ref["edited"] <= n
            assert 0 <= r["loss"] <= n * 70 * 10**6
            assert 0 <= r["single"] <= n
            assert (
                SIZE * r["single"] + 243 * (n - r["single"])
                <= r["peak"]
                <= n * SIZE - (n - r["single"])
            )
        out.extend(data)
    return out


def score(v):
    n = total(v, "steps")
    h = total(v, "hit_major")
    minority = total(v, "hit_minor")
    return dict(
        steps=n,
        major_fraction=pct(total(v, "n_major"), SIZE * n),
        observed=pct(h + minority, SIZE * n),
        major=pct(h, total(v, "n_major")),
        minor=pct(minority, total(v, "n_minor")),
        constant=pct(total(v, "single"), n),
        peak=pct(total(v, "peak"), SIZE * n),
        objective=round(total(v, "loss") / (n * 10**6), 6),
    )


def measure(data):
    d = {}
    for tag, part in [
        ("early", [r for r in data if r["end"] <= 128]),
        ("late", [r for r in data if r["begin"] == 1537]),
    ]:
        g = group(part, "arm", "seed")
        order = d[tag] = {}
        for (a,), v in group(part, "arm").items():
            rec = order[a] = score(v)
            for k in ("observed", "minor"):
                rec["minus_balance_" + k] = difference(
                    score(g[a, s])[k] - score(g["balance", s])[k] for s in SEEDS
                )
    return d


def check_skew(root):
    out = {}
    for k in WORLDS:
        data = validate(root, k)
        out[k] = measure(data)
    for a, b in zip(WORLDS[:2], WORLDS[2:]):
        for j in ["early", "late"]:
            assert out[a][j]["plain"]["major_fraction"] == out[b][j]["plain"]["major_fraction"]
    return out
