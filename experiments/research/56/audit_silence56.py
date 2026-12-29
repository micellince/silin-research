"""Verify the selective-objection experiment independently of the earlier two parts."""

from itertools import product

from audit56 import difference, group, index, pct, read, total

ARMS = ("approve", "skip", "calibrated", "uncertain")
CASES = ("correct", "rare", "unrelated")
CUTS = {1: 16, 17: 64, 65: 512, 513: 1536, 1537: 2048}
SEEDS = tuple(range(5657, 5689))


def validate(path, seeds=SEEDS):
    rows = []
    for seed in seeds:
        data = read(path, str(seed))
        d = index(data, "case", "arm", "begin")
        assert d.keys() == set(product(CASES, ARMS, CUTS))
        for (c, a, b), r in d.items():
            n = r["n"] = CUTS[b] + 1 - b
            assert r["seed"] == seed and r["end"] == CUTS[b]
            assert r["edited"] == d["correct", "skip", b]["edited"]
            assert all(0 <= r[x] <= n for x in ("goal", "edited", "events", "false_alarm", "missed"))
            assert r["false_alarm"] <= min(r["goal"], r["events"])
            assert n - r["goal"] == r["missed"] + r["events"] - r["false_alarm"]
            assert r["updates"] == (r["events"] if a == "skip" else n)
            assert all(0 <= r[x] <= n * 1000000 for x in ("mass", "forecast", "square"))
            if c == "unrelated":
                assert r["events"] == d[c, "skip", b]["events"]
                if a == "calibrated":
                    assert r["forecast"] == 333333 * n and r["mass"] == 27778 * n
                    assert r["square"] == 444444 * r["goal"] + 111111 * (n - r["goal"])
        rows.extend(data)
    return rows


def summarize(rows):
    out = {}
    for (c,), v in group(rows, "case").items():
        here = out[c] = {}
        for b, e in list(CUTS.items()) + [(1, 2048)]:
            part = [r for r in v if r["begin"] >= b and r["end"] <= e]
            at = here[f"{b}-{e}"] = {}
            by = group(part, "arm", "seed")
            for (a,), p in group(part, "arm").items():
                n = total(p, "n")
                events = total(p, "events")
                item = at[a] = dict(
                    steps=n,
                    events=events,
                    spurious=total(p, "false_alarm"),
                    missed=total(p, "missed"),
                    goal=pct(total(p, "goal"), n),
                    errors_when_quiet=pct(total(p, "missed"), n - events),
                    forecast=pct(total(p, "forecast"), n * 1000000),
                    mass=pct(total(p, "mass"), n * 1000000),
                    brier=round(total(p, "square") / n / 1e6, 7),
                )
                for alt in ("uncertain", "skip"):
                    item[alt + "_minus_goal"] = difference(
                        100 * (total(by[alt, s], "goal") - total(g, "goal")) / total(g, "n")
                        for (s,), g in group(p, "seed").items()
                    )
    return out


if __name__ == "__main__":
    # Keep this summary separate so the main counts remain byte-for-byte reproducible.
    from argparse import ArgumentParser
    from pathlib import Path

    from feedback_stats import verify

    p = ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent / "results")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    verify(lambda path: summarize(validate(path)), args.dir / "silence", args.write)
    print("Selective objection counts verified")
