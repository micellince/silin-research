"""Rebuild rare-cue summaries by seed before any paired comparisons."""

from itertools import product

from audit56 import difference, group, index, pct, read, total

SEEDS = tuple(range(5633, 5657))
RATES = (2, 20)
CASES = ("same", "decoy")
ARMS = ("motion", "merged", "sparse", "mix")
CUTS = {1: 16, 17: 64, 65: 512, 513: 1536, 1537: 2048}
BANDS = {0: 1, 1: 4, 4: 16, 16: 2049}


def validate(root, seeds=SEEDS):
    observed = []
    for s in seeds:
        data = read(root / "clues", str(s))
        d = index(data, "rate", "case", "arm", "begin", "prior")
        paths = group(data, "rate", "case", "arm")
        assert set(paths) == set(product(RATES, CASES, ARMS))
        for (rate, c, a), rows in paths.items():
            seen = 0
            split = group(rows, "begin")
            assert {k[0] for k in split} == set(CUTS)
            for b, end in CUTS.items():
                p = split[b,]
                assert total(p, "n") == end - b + 1
                for r in p:
                    i = r["prior"]
                    ref = d[rate, "same", "motion", b, i]
                    assert all(r[k] == ref[k] for k in ("n", "clues", "before", "edited"))
                    assert r["seed"] == s and r["end"] == end and r["before"] == seen
                    assert r["n"] > 0 and i <= seen < BANDS[i]
                    assert all(0 <= r[k] <= r["n"] for k in ("goal", "clues", "edited"))
                    if a == "mix":
                        assert 0 < r["share"] <= r["n"] * 1000000
                        if seen == 0:
                            assert r["share"] == 500000 * r["n"]
                    else:
                        assert r["share"] == 0
                    seen += r["clues"]
                    assert seen <= BANDS[i]
        low, high = [total(paths[v, "same", "motion"], "clues") for v in RATES]
        assert low <= high
        observed.extend(data)
    return observed


def summarize(rows):
    out = {}
    for (rate, c), subset in group(rows, "rate", "case").items():
        dst = out.setdefault(str(rate), {}).setdefault(c, {})
        p = group([r for r in subset if r["arm"] == "motion"], "seed")
        amounts = [total(v, "clues") for v in p.values()]
        dst["received"] = dict(
            seeds=len(p),
            minimum=min(amounts),
            maximum=max(amounts),
            zero=amounts.count(0),
            total=sum(amounts),
        )
        batches = {"all": subset, "late": [r for r in subset if r["begin"] == 1537]}
        for prior in BANDS:
            batches["seen_" + str(prior)] = [r for r in subset if r["prior"] == prior]
        for tag, part in batches.items():
            dst[tag] = block = {}
            gs = group(part, "seed", "arm")
            for (a,), v in group(part, "arm").items():
                p = group(v, "seed")
                n = total(v, "n")
                block[a] = dict(
                    n=n,
                    seeds=len(p),
                    goal=pct(total(v, "goal"), n),
                    weight=pct(total(v, "share"), n * 1000000) if a == "mix" else None,
                    mix_minus_goal=difference(
                        100 * (total(gs[s, "mix"], "goal") - total(pv, "goal")) / total(pv, "n")
                        for (s,), pv in p.items()
                    ),
                )
    return out
