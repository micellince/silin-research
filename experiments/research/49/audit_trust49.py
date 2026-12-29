"""Independent check of resource use, triggers, performance and return of prior conditions."""

from itertools import product

from audit49 import S, difference, group, index, pct, read, total

SEEDS = tuple(range(4951, 4975))
CASES = ("calm", "noise60", "noise825", "erased", "field", "code", "both", "field60")
ARMS = ("steady", "high", "low", "check", "trial")
EVENTS = ("reset", "calibrate", "restore", "challenge", "promote")
CUTS = {1: 1, 2: 16, 17: 128, 129: 768, 769: 1024, 1025: 1025, 1026: 1040, 1041: 1152, 1153: 1280}


def validate(root, seeds=SEEDS):
    rows = []
    for s in seeds:
        data = read(root / "trust", str(s))
        indexed = index(data, "world", "arm", "begin")
        assert set(indexed) == set(product(CASES, ARMS, CUTS))
        for (name, arm, i), r in indexed.items():
            t = r["end"] - i + 1
            assert r["seed"] == s and r["end"] == CUTS[i]
            assert 0 <= r["point"] <= t and 0 <= r["goal"] <= t
            assert 0 <= r["obs"] - r["point"] <= (S - 1) * t and 0 <= r["clean"] <= t * S
            assert all(0 <= r[e] <= t for e in EVENTS)
            if arm == "steady":
                assert not any(r[e] for e in EVENTS)
            if arm != "trial":
                assert r["challenge"] == r["promote"] == 0
            else:
                assert not r["reset"]
            if i == 1:
                assert all(
                    r[k] == indexed[name, "steady", i][k] for k in ("obs", "clean", "point", "goal")
                )
            r["frames"] = t
        for (name, arm), v in group(data, "world", "arm").items():
            assert total(v, "frames") == 1280 and 0 <= total(v, "challenge") - total(v, "promote") <= 1
        rows.extend(data)
    return rows


def calculate(rows, seeds=SEEDS):
    result = {}
    for (world,), data in group(rows, "world").items():
        study = result[world] = {}
        for tag, part in [
            ("early", [r for r in data if r["end"] <= 128]),
            ("late", [r for r in data if r["begin"] == 769]),
            ("test", [r for r in data if r["end"] <= 1024]),
            ("return16", [r for r in data if 1025 <= r["begin"] <= 1040]),
            ("return_all", [r for r in data if r["begin"] >= 1025]),
        ]:
            out = study[tag] = {}
            for (arm,), v in group(part, "arm").items():
                n = total(v, "frames")
                r = out[arm] = dict(
                    frames=n,
                    obs=pct(total(v, "obs"), n * S),
                    clean=pct(total(v, "clean"), n * S),
                    goal=pct(total(v, "goal"), n),
                    point=pct(total(v, "point"), n),
                )
                r.update({e: total(v, e) for e in EVENTS})
                r["discarded_any"] = sum(
                    total(segment, "reset") > 0 or total(segment, "promote") > 0
                    for segment in group(v, "seed").values()
                )
            grouped = group(part, "arm", "seed")
            out["paired"] = {}
            for a, b in [("check", "high"), ("trial", "high"), ("trial", "check"), ("trial", "low")]:
                out["paired"][a + "-" + b] = difference(
                    100
                    * (total(grouped[a, s], "obs") - total(grouped[b, s], "obs"))
                    / (total(grouped[b, s], "frames") * S)
                    for s in seeds
                )
    return result


def check(root):
    return calculate(validate(root))
