"""Verify and summarize raw counts for implicit next-input feedback."""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

CASES = ("same", "flip", "switch", "absent", "decoy")
ARMS = ("both", "fixed", "freeze", "blind", "table")
SEEDS = tuple(range(5601, 5633))
CUTS = {1: 1, 2: 16, 17: 64, 65: 512, 513: 1536, 1537: 2048}


def read_rows(root, seeds=SEEDS):
    rows = []
    for s in seeds:
        data = read(root / "walk", str(s))
        d = index(data, "case", "arm", "begin")
        assert set(d) == set(product(CASES, ARMS, CUTS))
        for (c, a, b), r in d.items():
            n = r["n"] = CUTS[b] + 1 - b
            assert r["seed"] == s and r["end"] == CUTS[b]
            assert all(0 <= r[k] <= n for k in ("forward", "hit", "goal", "edited", "fresh", "novel"))
            assert r["edited"] == d["same", "both", b]["edited"]
            assert r["novel"] <= min(r["fresh"], r["goal"])
            assert r["goal"] - r["novel"] <= n - r["fresh"]
            assert 0 <= r["plus"] and 0 <= r["none"] and r["plus"] + r["none"] <= n * 1000001
            assert n * 287681 <= r["loss"] <= n * 1386295
            if c == "decoy":
                assert all(r[k] == d["same", a, b][k] for k in r if k not in ("case", "goal", "novel"))
            if c == "absent":
                assert r["forward"] == d[c, "blind", b]["forward"]
            if b == 1 and c in ("flip", "decoy", "absent", "switch"):
                ref = d["same" if c == "flip" else "decoy", a, 1]
                assert r["goal"] == ref["goal"] and r["fresh"] == ref["fresh"]
            if a == "blind":
                assert r["hit"] == r["forward"] and r["loss"] == n * 693147
            if a in ("freeze", "blind"):
                assert all(r[k] == n * d["same", a, 1][k] for k in ("plus", "none"))
            if a == "fixed":
                assert abs(r["plus"] + r["none"] - n * 1000000) <= n
            if a == "freeze" and b == 1:
                assert all(r[k] == d[c, "both", b][k] for k in r if k != "arm")
        assert all(total(part, "fresh") < 729 for part in group(data, "case", "arm").values())
        rows.extend(data)
    return rows


def stats(rows):
    out = {}
    for (c,), v in group(rows, "case").items():
        target = out[c] = {}
        for b, e in list(CUTS.items()) + [(1, 2048)]:
            part = [r for r in v if b <= r["begin"] and r["end"] <= e]
            at = target[f"{b}-{e}"] = {}
            ix = group(part, "arm", "seed")
            for (a,), p in group(part, "arm").items():
                n = total(p, "n")
                u = total(p, "fresh")
                item = at[a] = dict(
                    steps=n,
                    fresh=u,
                    new_hit=pct(total(p, "novel"), u) if u else None,
                    nll=round(total(p, "loss") / n / 1e6, 7),
                )
                for k in ("goal", "forward", "hit", "edited"):
                    item[k] = pct(total(p, k), n)
                for k in ("plus", "none"):
                    item[k] = pct(total(p, k), n * 1000000)
                item["both_minus_goal"] = difference(
                    100 * (total(ix["both", seed], "goal") - total(rs, "goal")) / total(rs, "n")
                    for (seed,), rs in group(p, "seed").items()
                )
    return out


def check(root):
    from audit_clue56 import summarize, validate

    return {"walk": stats(read_rows(root)), "clue": summarize(validate(root))}


if __name__ == "__main__":
    cli(check, __file__)
