"""Check all three-way mappings and per-seed paired effects."""

from itertools import product

from audit55 import difference, group, index, pct, read, total

SEEDS = tuple(range(5533, 5557))
ARMS = ("rows", "routes", "all", "recent")
CUTS = {1: 1, 2: 16, 17: 64, 65: 128}
LABELS = ["m" + "".join(row) for row in product("012", repeat=3)] + ["random"]


def validate(root, seeds=SEEDS):
    data = []
    for s in seeds:
        rows = read(root / "maps", str(s))
        d = index(rows, "arm", "pattern", "begin")
        assert set(d) == set(product(ARMS, LABELS, CUTS))
        for (a, k, b), r in d.items():
            n = r["n"] = CUTS[b] - b + 1
            assert r["seed"] == s and r["end"] == CUTS[b]
            assert r["arity"] == (0 if k == "random" else len(set(k[1:])))
            assert all(0 <= r[j] <= n for j in ("correct", "after", "goal", "chosen", "exposed"))
            assert 1 <= r["coverage"] <= 3 and bool(r["exposed"]) == (r["coverage"] == 3)
            if b > 1:
                earlier = d[a, k, {2: 1, 17: 2, 65: 17}[b]]
                assert earlier["coverage"] <= r["coverage"]
                if earlier["coverage"] == 3:
                    assert r["exposed"] == n
            if b == 1:
                assert r["coverage"] == 1
            if k == "random":
                assert (
                    r["grid"] == ""
                    and r["goal"] == d["rows", k, b]["goal"]
                    and r["after"] == d["rows", k, b]["after"]
                )
            else:
                assert r["chosen"] <= r["grid"] <= r["chosen"] + n * 2
                if a == "recent" and b > 1 and earlier["coverage"] == 3:
                    assert r["grid"] == 3 * n
        data.extend(rows)
    return data


def summarize(rows):
    out = {}
    for (k, b), v in group(rows, "arity", "begin").items():
        block = out.setdefault(str(k), {}).setdefault(str(b), {})
        g = group(v, "arm", "seed")
        for (a,), p in group(v, "arm").items():
            n = total(p, "n")
            r = block[a] = dict(
                n=n,
                traces=len(p),
                all_seen=sum(z["coverage"] == 3 for z in p),
                grid=pct(total(p, "grid"), 3 * n) if k else None,
            )
            for key in ("correct", "after", "goal", "chosen"):
                r[key] = pct(total(p, key), n)
            for other in ("routes", "all", "recent"):
                r[other + "_minus_goal"] = difference(
                    100 * (total(g[other, s], "goal") - total(z, "goal")) / total(z, "n")
                    for (s,), z in group(p, "seed").items()
                )
    return out


def check_maps(root):
    return summarize(validate(root))
