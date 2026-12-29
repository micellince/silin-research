"""Verify counts and recompute paired comparisons, without NumPy."""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

ARMS = ("last", "counts", "fixed", "blend", "bank", "shift")
KINDS = ("live", "matched")
WORLDS = {"quiet": 0, "local": 2, "repeat": 6, "fresh": 6}
SEEDS = tuple(range(4701, 4749))


def subset(rows):
    width = total(rows, "width")
    n = len(rows)
    a = dict(
        blocks=n,
        first=pct(total(rows, "first"), 9 * n),
        early=pct(total(rows, "early"), 64 * 9 * n),
        late=pct(total(rows, "tail"), (width - 64 * n) * 9),
        untouched=pct(total(rows, "retained"), total(rows, "remaining")),
        observed64=pct(total(rows, "observed64"), 64 * n),
        observed=pct(total(rows, "observed"), width),
        saved=total(rows, "saved"),
        bank64=pct(total(rows, "recalled64"), 64 * n),
    )
    if rows[0]["kind"] == "live":
        a.update(goal64=pct(total(rows, "goal64"), 64 * n), goal=pct(total(rows, "goal"), width))
    return a


def paired(d, seeds, first, second, metric="early", period=range(3, 25)):
    def value(arm, s):
        a = [d[s, t, arm] for t in period]
        denominator = dict(
            early=576 * len(a),
            goal64=64 * len(a),
            tail=9 * (total(a, "width") - 64 * len(a)),
            retained=total(a, "remaining"),
        )[metric]
        return total(a, metric) / denominator

    return difference(100 * (value(first, s) - value(second, s)) for s in seeds)


def validate(rows, world, kind, seeds, expected, arms):
    d = index(rows, "seed", "block", "arm")
    assert set(d) == set(product(seeds, range(1, 25), arms))
    for (s, t, a), r in d.items():
        assert r["world"] == world and r["kind"] == kind
        ref = d[s, t, "blend"]
        for k in ("noise", "table", "width", "replaced", "changed"):
            assert r[k] == ref[k]
        if kind == "matched":
            assert r["remaining"] == ref["remaining"]
        assert (r["goal"] == r["goal64"] == "") == (kind == "matched")
        n = r["width"]
        assert (
            0 <= r["first"] <= 9
            and 0 <= r["early"] - r["first"] <= 63 * 9
            and 0 <= r["tail"] <= 9 * (n - 64)
        )
        assert 0 <= r["retained"] <= r["remaining"] <= 576
        assert 0 <= r["early"] - r["retained"] <= 576 - r["remaining"]
        assert 0 <= r["recalled64"] <= 64 and 0 <= r["recalled"] - r["recalled64"] <= n - 64
        assert 0 <= r["saved"] <= n // 32 + 1 and 0 <= r["changed"] <= n and 0 <= r["replaced"] <= n
        if a not in ("bank", "shift", "restart"):
            assert r["saved"] == r["recalled"] == 0
        for tag in ("observed", "goal") if kind == "live" else ("observed",):
            assert 0 <= r[tag + "64"] <= 64 and 0 <= r[tag] - r[tag + "64"] <= n - 64
        assert len(r["table"]) == 9 and all(
            set(r["table"][m : m + 3]) == set("NZP") for m in (0, 3, 6)
        )
        if t > 1 and expected is not None:
            assert sum(x != y for x, y in zip(r["table"], d[s, t - 1, a]["table"])) == expected
    for s in seeds:
        cells = [d[s, t, "blend"] for t in range(1, 25)]
        assert total(cells, "width") == 24000
        assert sorted(x["noise"] for x in cells) == [0] * 6 + [10] * 6 + [30] * 6 + [60] * 6
        assert all(520 <= x["width"] <= 1480 for x in cells)
        if world == "mixed":
            assert all(x["table"] != y["table"] for x, y in zip(cells, cells[1:]))
        if world in ("repeat", "fresh", "quiet"):
            assert len(set(x["table"] for x in cells)) == {"repeat": 2, "fresh": 24, "quiet": 1}[world]
    return d


def one(root, world, seeds, changes, arms=ARMS):
    result = {}
    live = None
    for kind in KINDS:
        rows = read(root, world + "-" + kind)
        d = validate(rows, world, kind, seeds, changes, arms)
        if kind == "live":
            live = d
        else:
            for (s, t, a), r in d.items():
                if a == "blend":
                    assert all(
                        r[k] == live[s, t, a][k] for k in r if k not in ("kind", "goal", "goal64")
                    )
        summary = result[kind] = {}
        for (a,), part in group(rows, "arm").items():
            core = [r for r in part if r["block"] > 2]
            mid = seeds[len(seeds) // 2]
            summary[a] = dict(
                first_switch=subset([r for r in part if r["block"] == 2])["early"],
                **subset(core),
                halves=[
                    subset([r for r in core if (r["seed"] < mid) == flag])["early"]
                    for flag in (True, False)
                ],
            )
            if kind == "live":
                summary[a]["by_noise"] = {
                    str(q): [subset(v)[key] for key in ("early", "late")]
                    for (q,), v in sorted(group(core, "noise").items())
                }
        summary["paired"] = {}
        for x, y in [
            ("blend", "last"),
            ("blend", "counts"),
            ("blend", "fixed"),
            ("bank", "blend"),
            *([("bank", "shift")] if arms == ARMS else [("restart", "bank"), ("restart", "blend")]),
        ]:
            summary["paired"][x + "-" + y] = {
                key: paired(d, seeds, x, y, key)
                for key in (("early", "tail", "goal64") if kind == "live" else ("early", "retained"))
            }
    return result, live


def series(root, worlds, seeds, arms):
    out = {}
    prefix = None
    for world, changes in worlds.items():
        out[world], d = one(root, world, seeds, changes, arms)
        # The rules depart only after the second phase in the two six-cell conditions.
        if world == "repeat":
            prefix = d
        if world == "fresh":
            for key, r in d.items():
                if key[1] <= 2:
                    assert all(r[k] == prefix[key][k] for k in r if k != "world")
        if world == "bursts":
            assert all(
                r["table"] == prefix[k]["table"] and r["replaced"] == prefix[k]["replaced"]
                for k, r in d.items()
            )
    return out


def check(root):
    result = series(root, WORLDS, SEEDS, ARMS)
    result["restart"] = series(
        root / "restart",
        dict(**WORLDS, mixed=None, bursts=6),
        tuple(range(4749, 4797)),
        ARMS[:-1] + ("restart",),
    )
    return result


if __name__ == "__main__":
    cli(check, __file__)
