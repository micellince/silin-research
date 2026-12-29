"""Counts of repairs, attempts, and changes to the decision surface."""

from itertools import product

from audit49 import MODES, WINDOWS, S, difference, group, index, median, pct, read, total

SEEDS = tuple(range(4925, 4949))
WORLDS = ("field", "code", "both", "calm", "disturb", "independent")
ARMS = ("baseline", "bound", "reset", "row", "restore", "random")
EVENTS = ("activation", "stores", "resets", "rows", "restores")


def validate(root, kind, seeds=SEEDS):
    rows = []
    for seed in seeds:
        chunk = read(root / "adapt" / kind, str(seed))
        d = index(chunk, "arm", "mode", "phase", "begin")
        assert set(d) == set(product(ARMS, MODES, (1, 2, 3), WINDOWS))
        for (arm, mode, phase, begin), r in d.items():
            t = r["count"]
            assert (
                r["seed"] == seed
                and r["world"] == kind
                and r["end"] == WINDOWS[begin]
                and r["end"] - begin + 1 == t
            )
            assert 0 <= r["point"] <= t and 0 <= r["observed"] - r["point"] <= (S - 1) * t
            if mode == "live":
                assert 0 <= r["goal"] <= t
            else:
                assert r["goal"] == ""
            if arm == "baseline":
                assert all(
                    d[arm, "live", phase, begin][k] == r[k] for k in r if k not in ("mode", "goal")
                )
            if phase == begin == 1:
                assert d["baseline", "live", phase, begin]["observed"] == r["observed"]
            assert all(0 <= r[k] <= t for k in EVENTS)
            assert r["rows"] <= r["activation"] and r["resets"] + r["restores"] <= r["activation"]
            if arm in ("baseline", "bound"):
                assert not sum(r[k] for k in EVENTS)
            if arm in ("reset", "row"):
                assert r["restores"] == r["stores"] == 0
            if arm == "reset":
                assert r["resets"] == r["activation"] and r["rows"] == 0
            if arm == "row":
                assert r["resets"] == 0
            assert t * S // 3 <= r["dominant"] <= t * S and 3333 * t <= r["confidence"] <= 10000 * t
        rows.extend(chunk)
    return rows


def score(v, seeds):
    frames = total(v, "count")
    approx = dict(
        frames=frames,
        observed=pct(total(v, "observed"), frames * S),
        point=pct(total(v, "point"), frames),
        confidence=pct(total(v, "confidence"), frames * 10000),
        dominant=pct(total(v, "dominant"), frames * S),
    )
    if v[0]["mode"] == "live":
        approx.update(goal=pct(total(v, "goal"), frames))
    approx.update({k: total(v, k) for k in EVENTS})
    cuts = group(v, "seed")
    by_seed = {s: total(cuts[s,], "observed") / (S * total(cuts[s,], "count")) for s in seeds}
    approx["below80"] = sum(x < 0.8 for x in by_seed.values())
    approx["median"] = round(100 * median(by_seed.values()), 5)
    return approx, by_seed


def calculate(rows, seeds=SEEDS):
    results = {}
    for (mode, phase), data in group(rows, "mode", "phase").items():
        rep = results.setdefault(mode, {})[str(phase)] = {}
        for span, filtered in [
            ("early", [r for r in data if r["end"] <= 128]),
            ("late", [r for r in data if r["end"] == 2000]),
            ("all", data),
        ]:
            report = rep[span] = {}
            scores = {}
            for (arm,), v in group(filtered, "arm").items():
                record, scores[arm] = score(v, seeds)
                if span == "early":
                    record["windows"] = [
                        pct(total(part, "observed"), total(part, "count") * S)
                        for _, part in sorted(group(v, "begin").items())
                    ]
                report[arm] = record
            if span == "early":
                for arm in ARMS:
                    report[arm]["restore_minus_this"] = difference(
                        100 * (scores["restore"][s] - scores[arm][s]) for s in seeds
                    )
    return results


def check_adapt(root):
    result = {}
    first = None
    for kind in WORLDS:
        rows = validate(root, kind)
        prefix = [r for r in rows if r["phase"] == 1]
        if kind == "field":
            first = prefix
        elif kind != "independent":
            assert all(all(p[k] == r[k] for k in p if k != "world") for p, r in zip(first, prefix))
        result[kind] = calculate(rows)
    return result
