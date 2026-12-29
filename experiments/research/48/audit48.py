"""Independent tabulation from integer prediction counts and rounded per-step losses."""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

SEEDS = tuple(range(4801, 4849))
ARMS = ("long", "prior", "bias", "gate", "direct", "echo")
WORLDS = ("quiet", "local", "repeat", "fresh", "mixed", "bursts")
SCALE = 1000000


def summarize(rows):
    n = total(rows, "width")
    report = {"steps": n}
    for name, den in zip(("early", "rest", "all"), (64 * len(rows), n - 64 * len(rows), n)):
        cols = ["grid", "actual", "loss", "short", "changed"] + (
            ["goal"] if rows[0]["mode"] == "live" else []
        )
        for k in cols:
            value = sum(
                total(rows, p + "_" + k) for p in (("early", "rest") if name == "all" else (name,))
            )
            if k == "loss":
                rate = round(value / (den * SCALE), 8)
            else:
                rate = pct(value, den * dict(grid=9, short=SCALE, changed=9).get(k, 1))
            report[name + "_" + k] = rate
    return report


def paired(d, x, y, total_n, tag):
    diffs = []
    for seed in total_n:
        a, b = d[seed, x][tag], d[seed, y][tag]
        diffs.append(a - b)
    result = difference(diffs)
    if tag.endswith("loss"):
        result["delta_nats"] = round(sum(diffs) / len(diffs), 8)
        result["median_nats"] = result.pop("median_pp")
        del result["delta_pp"]
    return result


def validate(root, world, arms=ARMS, seeds=SEEDS):
    report = {}
    for mode in ("live", "matched"):
        rows = read(root, world + "-" + mode)
        d = index(rows, "seed", "block", "arm")
        assert set(d) == set(product(seeds, range(1, 25), arms))
        if mode == "live":
            live = d
        for (s, t, a), r in d.items():
            assert r["world"] == world and r["mode"] == mode
            assert 520 <= r["width"] <= 1480 and r["noise"] in (0, 10, 30, 60)
            for k in ("early_edited", "rest_edited", "noise", "width"):
                assert r[k] == live[s, t, "prior"][k]
            if a == "prior" and mode == "matched":
                assert all(
                    r[k] == live[s, t, a][k] for k in r if k not in ("mode", "early_goal", "rest_goal")
                )
            for p, n in (("early_", 64), ("rest_", r["width"] - 64)):
                assert 0 <= r[p + "grid"] <= 9 * n and 0 <= r[p + "loss"] <= 6 * SCALE * n
                assert 0 <= r[p + "short"] <= SCALE * n and 0 <= r[p + "changed"] <= 9 * n
                assert 0 <= r[p + "actual"] <= n and 0 <= r[p + "edited"] <= n
                if mode == "live":
                    assert 0 <= r[p + "goal"] <= n
                else:
                    assert r[p + "goal"] == ""
                if a == "long":
                    assert not r[p + "short"]
                if a == "prior":
                    assert not r[p + "changed"]
                if mode == "matched":
                    assert abs(r[p + "grid"] - d[s, t, "prior"][p + "grid"]) <= r[p + "changed"]
        for s in seeds:
            assert sum(d[s, b, "prior"]["width"] for b in range(1, 25)) == 24000
        core = [r for r in rows if r["block"] >= 3]
        stats = report[mode] = {}
        individuals = {key: summarize(v) for key, v in group(core, "seed", "arm").items()}
        for (a,), v in group(core, "arm").items():
            stats[a] = summarize(v)
            stats[a]["halves"] = [
                {k: sub[k] for k in ("early_grid", "all_loss")}
                for sub in [
                    summarize([r for r in v if (r["seed"] < seeds[len(seeds) // 2]) == flag])
                    for flag in (True, False)
                ]
            ]
        stats["paired"] = {}
        pairs = (
            [
                ("gate", "prior"),
                ("gate", "bias"),
                ("gate", "direct"),
                ("gate", "echo"),
                ("gate", "long"),
            ]
            if arms == ARMS
            else [
                ("split", "gate"),
                ("split", "prior"),
                ("split", "sharp"),
                ("slope", "prior"),
                ("sharp", "prior"),
            ]
        )
        for a, b in pairs:
            stats["paired"][a + "-" + b] = {
                k: paired(individuals, a, b, seeds, k)
                for k in (
                    ("early_grid", "all_loss", "early_goal")
                    if mode == "live"
                    else ("early_grid", "all_loss", "all_actual")
                )
            }
    return report, live


def series(root, arms, seeds):
    reports = {}
    first = None
    for w in WORLDS:
        reports[w], d = validate(root, w, arms, seeds)
        if w == "repeat":
            first = d
        if w in ("mixed", "fresh"):
            for key, r in d.items():
                if key[1] <= 2:
                    assert all(r[k] == first[key][k] for k in r if k != "world")
    return reports


def check(root):
    out = series(root, ARMS, SEEDS)
    out["split"] = series(
        root / "split", ("long", "prior", "sharp", "gate", "slope", "split"), tuple(range(4849, 4897))
    )
    return out


if __name__ == "__main__":
    cli(check, __file__)
