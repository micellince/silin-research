"""Arithmetic and causality checks on counts, one full trajectory and two cohorts."""

import sys
from itertools import product
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

FIRST = tuple(range(4601, 4633))
MORE = tuple(range(4633, 4665))
MAIN = ("online", "plain", "frozen", "echo", "mistimed", "planned", "delayed", "last")
EXTRA = ("online", "plain", "local", "overwrite", "last", "counts", "archive")
SPANS = {"start": (1, 3000), "switch": (3001, 3000), "return": (6001, 4000)}
SYMBOLS = "NZP"


def trace(root, live):
    rules = index(read(root, "rules"), "seed")
    assert set(rules) == set(product(FIRST))
    for r in rules.values():
        for f in "abc":
            s = r[f]
            assert len(s) == 9
            for i in range(3):
                assert set(s[3 * i : 3 * i + 3]) == set(s[i::3]) == set(SYMBOLS)
        for f in "ac":
            assert sum(x != y for x, y in zip(r[f], r["b"])) == 6
    traj = read(root, "trajectory")
    assert len(traj) == 10000
    u = traj[0]["u"]
    law = rules[FIRST[0],]
    for name, (start, length) in SPANS.items():
        record = live[FIRST[0], "online", name]
        truth = law["b" if name == "switch" else "a"]
        series = {
            k: [] for k in ["observed", "achieved", "grid", "good_plan", "changed", "redirected"]
        }
        for pos in range(start - 1, start - 1 + length):
            x = traj[pos]
            assert (
                x["step"] == pos + 1
                and x["seed"] == FIRST[0]
                and x["arm"] == "online"
                and x["learned"] == 1
            )
            assert x["u"] == u and len(x["before"]) == 9 and set(x["before"]) <= set(SYMBOLS)
            base = 3 * SYMBOLS.index(u)
            target = base + SYMBOLS.index(x["plan"])
            key = base + SYMBOLS.index(x["execute"])
            if x["goal"] in x["before"][base : base + 3]:
                assert x["before"][target] == x["goal"]
            assert truth[key] == x["following"] and x["prediction"] == x["before"][key]
            series["grid"].append(sum(a == b for a, b in zip(truth, x["before"])))
            assert series["grid"][-1] == x["hits"]
            series["observed"].append(truth[key] == x["prediction"])
            series["achieved"].append(truth[key] == x["goal"])
            series["good_plan"].append(truth[target] == x["goal"])
            series["redirected"].append(key != target)
            series["changed"].append(x["changed"])
            u = x["following"]
        for k, v in series.items():
            assert sum(v) == record[k]
            if k + "_64" in record:
                assert sum(v[:64]) == record[k + "_64"] and sum(v[-256:]) == record[k + "_256"]
        g = series["grid"]
        assert record["wait"] == next(
            (i for i in range(length - 31) if sum(g[i : i + 32]) == 9 * 32), ""
        )


def waiting(v):
    times = [x["wait"] for x in v if x["wait"] != ""]
    return dict(median_if_recovered=median(times) if times else None, unrecovered=len(v) - len(times))


def first(root):
    detail = {}
    summary = {}
    for kind in ("live", "matched"):
        rows = read(root, kind)
        d = detail[kind] = index(rows, "seed", "arm", "phase")
        assert set(d) == set(product(FIRST, MAIN, SPANS))
        for (seed, arm, phase), r in d.items():
            start, length = SPANS[phase]
            assert r["turns"] == length and r["mode"] == kind and 0 <= r["initial"] <= 9
            assert r["updates"] == (
                0
                if arm == "frozen"
                else length - ({"mistimed": 1, "delayed": 32}.get(arm, 0) if start == 1 else 0)
            )
            assert 0 <= r["changed"] <= r["updates"]
            assert r["wait"] == "" or 0 <= r["wait"] <= length - 32
            for key, n in [("grid", 9), ("observed", 1)] + (
                [("achieved", 1)] if kind == "live" else []
            ):
                assert 0 <= r[key + "_64"] <= 64 * n and 0 <= r[key + "_256"] <= 256 * n
                assert 0 <= r[key] - r[key + "_64"] - r[key + "_256"] <= (length - 320) * n
            if arm == "frozen":
                assert r["grid"] == length * r["initial"]
            if start == 1:
                assert r["initial"] == d[seed, "online", phase]["initial"]
            if kind == "matched" and arm == "online":
                assert all(r[k] == detail["live"][seed, arm, phase][k] for k in r if k != "mode")
        results = summary[kind] = {}
        for (name,), v in group(rows, "arm").items():
            n = total(v, "turns")
            stats = results[name] = dict(
                turns=n,
                updates=total(v, "updates"),
                changed=total(v, "changed"),
                grid=pct(total(v, "grid"), n * 9),
                observed=pct(total(v, "observed"), n),
            )
            if kind == "live":
                stats.update(goal=pct(total(v, "achieved"), n), redirected=total(v, "redirected"))
            for (phase,), part in group(v, "phase").items():
                num = len(part)
                s = stats[phase] = dict(
                    hits64=total(part, "grid_64"),
                    grid64=pct(total(part, "grid_64"), num * 576),
                    grid256=pct(total(part, "grid_256"), num * 256 * 9),
                    observed64=pct(total(part, "observed_64"), num * 64),
                    **waiting(part),
                )
                if kind == "live":
                    s["goal64"] = pct(total(part, "achieved_64"), num * 64)
                if phase == "switch":
                    s["halves"] = [
                        pct(sum(d[x, name, phase]["grid_64"] for x in half), 16 * 576)
                        for half in (FIRST[:16], FIRST[16:])
                    ]
                    s["online_minus_this"] = difference(
                        100 * (d[x, "online", phase]["grid_64"] - d[x, name, phase]["grid_64"]) / 576
                        for x in FIRST
                    )
    trace(root, detail["live"])
    curve = read(root, "curve")
    assert len(index(curve, "phase", "arm", "step")) == 128 * len(SPANS) * len(MAIN)
    for (phase, arm), v in group(curve, "phase", "arm").items():
        start = SPANS[phase][0]
        assert [x["step"] for x in v] == list(range(start, start + 128))
        for k in ("grid", "observed", "achieved"):
            assert total(v[:64], k) == sum(detail["live"][s, arm, phase][k + "_64"] for s in FIRST)
    return summary


def second(root):
    result = {}
    data = {}
    for groupname in ("intervention", "shared", "novel", "noise"):
        rows = read(root, groupname)
        d = data[groupname] = index(rows, "seed", "arm", "phase", "noise")
        assert set(d) == set(
            product(MORE, EXTRA, SPANS, ([10, 30, 60] if groupname == "noise" else [0]))
        )
        for (s, a, p, q), row in d.items():
            assert row["turns"] == SPANS[p][1]
            assert row["replaced"] == d[s, "online", p, q]["replaced"]
            if q == 0:
                assert row["replaced"] == 0
            assert (
                0 <= row["early"] <= 576
                and 0 <= row["total"] - row["early"] - row["tail"] <= (row["turns"] - 320) * 9
            )
            assert 0 <= row["observed"] <= row["turns"]
            assert (row["goal"] == "") == (groupname == "shared")
            for suffix, length in [("", row["turns"]), ("64", 64)]:
                for which, maximum in [("own", length), ("others", 8 * length)]:
                    assert (
                        0 <= row["fixed_" + which + suffix] + row["hurt_" + which + suffix] <= maximum
                    )
                if a in ("local", "overwrite", "last", "counts"):
                    assert not row["hurt_others" + suffix] and not row["fixed_others" + suffix]
            if a == "overwrite":
                assert all(row[k] == d[s, "last", p, q][k] for k in row if k != "arm")
            if groupname == "novel" and p != "return" or groupname == "shared" and a == "online":
                ignore = ["goal", "goal64"] if groupname == "shared" else []
                assert all(
                    row[k] == data["intervention"][s, a, p, 0][k]
                    for k in row
                    if k not in ["group", *ignore]
                )
        if groupname == "noise":
            continue
        out = result[groupname] = {}
        for (phase, arm), v in group(rows, "phase", "arm").items():
            count = len(v)
            r = out.setdefault(phase, {})[arm] = dict(
                grid64=pct(total(v, "early"), count * 576),
                fixed_own=total(v, "fixed_own64"),
                hurt_others=total(v, "hurt_others64"),
                **waiting(v),
            )
            if groupname != "shared":
                r.update(goal64=pct(total(v, "goal64"), count * 64))
            if arm == "archive":
                r["restorations"] = total(v, "restored")
                r["minus_online"] = difference(
                    (x["early"] - d[x["seed"], "online", phase, 0]["early"]) * 100 / 576 for x in v
                )
    result["noise"] = {}
    for (q, a), rows in group(
        [*data["intervention"].values(), *data["noise"].values()], "noise", "arm"
    ).items():
        n = total(rows, "turns")
        result["noise"].setdefault(str(q), {})[a] = dict(
            grid=pct(total(rows, "total"), 9 * n),
            observed=pct(total(rows, "observed"), n),
            goal=pct(total(rows, "goal"), n),
            early=pct(total([x for x in rows if x["phase"] == "switch"], "early"), 576 * len(MORE)),
        )
    rows = read(root, "history")
    d = index(rows, "seed", "arm", "history", "test", "common")
    assert set(d) == set(product(MORE, EXTRA, "AC", "AC", (0, 8, 32, 128, 512, 3000)))
    result["history"] = {}
    for (s, a, h, q, n), row in d.items():
        assert 0 <= row["initial"] <= 9 and 0 <= row["first8"] - row["initial"] <= 7 * 9
        assert 0 <= row["first64"] - row["first8"] <= 56 * 9
        if a == "overwrite":
            assert row["first64"] == d[s, "last", h, q, n]["first64"]
    for (a, n), v in group(rows, "arm", "common").items():

        def pair(seed, seen, field, a=a, n=n):
            return sum(
                d[seed, a, h, h if seen else other, n][field] for h, other in [("A", "C"), ("C", "A")]
            )

        r = result["history"].setdefault(str(n), {})[a] = {}
        for tag, field, width in [("first8", "first8", 8), ("first64", "first64", 64)]:
            seen, unseen = [[pair(s, flag, field) for s in MORE] for flag in (True, False)]
            maximum = 18 * width
            r[tag] = dict(
                seen=pct(sum(seen), maximum * len(MORE)),
                unseen=pct(sum(unseen), maximum * len(MORE)),
                **difference(100 * (x - y) / maximum for x, y in zip(seen, unseen)),
            )
    return result


def check(root):
    return dict(primary=first(root), followup=second(root))


if __name__ == "__main__":
    cli(check, __file__)
