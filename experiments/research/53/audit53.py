"""Standard library re-analysis of the two object experiments."""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

ARMS = ("one", "two", "split", "table", "vote", "no_hint", "known")
PILOT = tuple(range(5301, 5325))
FRESH = tuple(range(5325, 5349))
BREAKS = (0, 1, 16, 64, 1024, 1536, 1537, 1552, 1600, 2560, 3072, 3073, 3088, 3136, 3584, 4096)
CUTS = {x + 1: y for x, y in zip(BREAKS, BREAKS[1:])}
PERIODS = dict(
    a=(1025,),
    b=(2561,),
    back=(3585,),
    late=(1025, 2561, 3585),
    first=(1537, 3073),
    adapt=(1538, 3074),
    recover=(1553, 3089),
    all=tuple(CUTS),
)


def validate(root, driver, seeds):
    out = []
    for s in seeds:
        v = read(root / driver, str(s))
        d = index(v, "arm", "begin")
        assert set(d) == set(product(ARMS, CUTS))
        assert len({r["found"] for r in v}) == 1
        for (arm, i), r in d.items():
            assert (
                r["driver"] == driver
                and r["seed"] == s
                and r["end"] == CUTS[i]
                and r["found"] in (0, 1)
            )
            n = r["steps"] = CUTS[i] - i + 1
            assert 0 <= r["hit"] <= n and 0 <= r["nll"] <= n * 2302586
            assert 0 <= r["would"] <= n and 0 <= r["altered"] == d[driver, i]["altered"] <= n
            if arm == "no_hint":
                assert r["nll"] == 1098612 * n
            if arm != driver:
                assert all(r[k] == "" for k in ("goal", "top", "mass", "blank", "alignment"))
            else:
                assert 0 <= r["goal"] <= n and 0 <= r["top"] <= n
                assert min(r["blank"], r["mass"]) >= 0 and r["blank"] + r["mass"] <= n * 10**6 + n
                r["aligned"] = [int(k) for k in r["alignment"].split()]
                assert len(r["aligned"]) == 8 and all(n * 243 <= x <= 729 * n for x in r["aligned"])
        out.extend(v)
    return out


def measures(part):
    t = total(part, "steps")
    out = dict(
        n=t,
        hit=pct(total(part, "hit"), t),
        loss=round(total(part, "nll") / (10**6 * t), 6),
        hypothetical=pct(total(part, "would"), t),
    )
    if part[0]["goal"] != "":
        out.update(
            goal=pct(total(part, "goal"), t),
            top=pct(total(part, "top"), t),
            mass=pct(total(part, "mass"), t * 10**6),
            blank=pct(total(part, "blank"), t * 10**6),
        )
        for i, key in [(0, "whole"), (4, "split")]:
            both = 0
            same = 0
            scores = []
            for r in part:
                rows = r["aligned"][i : i + 4]
                direction = [int(rows[a] < rows[a + 1]) for a in [0, 2]]
                best = [max(rows[:2]), max(rows[2:])]
                scores.extend(best)
                if min(best) > 0.80 * r["steps"] * 729:
                    if direction[0] != direction[1]:
                        both += 1
                    else:
                        same += 1
            out[key] = dict(
                pairs=len(part),
                both_above80_different=both,
                both_above80_same=same,
                ambiguous=len(part) - both - same,
                best=pct(sum(scores), t * 2 * 729),
            )
    return out


def calc(rows):
    out = {}
    for period, points in PERIODS.items():
        part = [r for r in rows if r["begin"] in points]
        here = out[period] = {}
        for (a,), v in group(part, "arm").items():
            here[a] = measures(v)
        g = group(part, "seed", "arm")
        for key in ("hit", "would", "goal"):
            for a in ("one", "two", "table", "vote", "no_hint", "known"):
                if a not in here or (key == "goal" and "goal" not in here[a]):
                    continue
                if key == "goal" and "goal" not in here["split"]:
                    continue
                seeds = sorted({r["seed"] for r in part})
                here[a]["split_minus_" + key] = difference(
                    100 * (total(g[s, "split"], key) - total(g[s, a], key)) / total(g[s, a], "steps")
                    for s in seeds
                )
    return out


def check(root):
    first = validate(root, "split", PILOT)
    main = calc(first)
    driven = []
    by = {}
    for a in ARMS[:-1]:
        rows = validate(root / "active", a, FRESH)
        by[a] = calc(rows)
        driven.extend(r for r in rows if r["arm"] == a)
    d = index(driven, "seed", "begin", "arm")
    for (s, b, a), r in d.items():
        assert r["altered"] == d[s, b, "split"]["altered"]
        assert r["found"] == d[s, b, "split"]["found"]
        if b == 1:
            for k in ("alignment", "goal", "top", "mass", "blank"):
                assert r[k] == d[s, b, "split"][k]
    return dict(
        shared=main,
        matched_groups=sum(r["found"] for r in first if r["begin"] == 1 and r["arm"] == "split"),
        active={
            tag: {k: v for k, v in row.items() if k != "known"} for tag, row in calc(driven).items()
        },
        active_groups=sum(r["found"] for r in driven if r["begin"] == 1 and r["arm"] == "split"),
        per_driver=by,
    )


if __name__ == "__main__":
    cli(check, __file__)
