"""Independent arithmetic checks on per-block, per-reader event counts."""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)
ARMS = ("copies", "sources", "mean", "limit", "shared")
PARTS = ("first", "2-4", "5-16", "rest")
CELLS = 729
SOURCES = (1, 3, 9, 27, 81, 729)
SEEDS = tuple(range(5001, 5033))


def validate(root, kind, seeds):
    allrows = []
    for s in seeds:
        rows = read(root / kind, str(s))
        d = index(rows, "block", "part", "arm", "sources")
        assert set(d) == set(product(range(1, 25), PARTS, ARMS, SOURCES))
        for (block, part, a, n), r in d.items():
            assert r["seed"] == s and r["world"] == kind
            ref = d[block, part, "sources", 9]
            assert all(r[k] == ref[k] for k in ("steps", "pulses", "after", "train_a", "train_b"))
            t = r["steps"]
            if part == "rest":
                assert 144 <= t <= 336
            else:
                assert t == {"first": 1, "2-4": 3, "5-16": 12}[part]
            assert 0 <= r["mistakes"] == (r["chosen"] if block % 2 else t - r["chosen"]) <= t
            assert 0 <= r["switched"] <= t and (part != "first" or r["switched"] == 0)
            assert 0 <= r["pulses"] + r["after"] <= t
            assert 0 <= r["bad_after"] <= min(r["mistakes"], r["after"])
            if kind == "independent":
                assert r["pulses"] == r["after"] == 0
            if (a, n) == ("sources", 9):
                assert 0 <= r["goals"] <= t
            else:
                assert r["goals"] == ""
            assert 0 <= r["actual"] <= t * CELLS
            if n == 1 and a in ("limit", "mean") or n == 729 and a == "copies":
                b = d[block, part, "sources", n]
                assert all(b[k] == r[k] for k in r if k != "arm")
        allrows.extend(rows)
    return allrows


def calculate(rows, seeds):
    result = {}
    for (part,), data in group(rows, "part").items():
        info = result[part] = {}
        for (arm, m), rs in group(data, "arm", "sources").items():
            n = total(rs, "steps")
            after = total(rs, "after")
            values = dict(
                steps=n,
                wrong=pct(total(rs, "mistakes"), n),
                actual=pct(total(rs, "actual"), n * CELLS),
                changes=total(rs, "switched"),
                after=after,
                after_wrong=total(rs, "bad_after"),
                following=pct(total(rs, "bad_after"), after) if after else None,
            )
            if (arm, m) == ("sources", 9):
                values.update(driver_goal=pct(total(rs, "goals"), n))
            info.setdefault(str(m), {})[arm] = values
    stable = group([r for r in rows if r["part"] == "rest"], "seed", "arm", "sources")
    for m in SOURCES:
        for a, b in [
            ("copies", "sources"),
            ("sources", "shared"),
            ("sources", "limit"),
            ("mean", "limit"),
        ]:
            delta = []
            for s in seeds:
                left, right = (stable[s, arm, m] for arm in (a, b))
                assert total(left, "steps") == total(right, "steps")
                delta.append(
                    100 * (total(left, "mistakes") - total(right, "mistakes")) / total(left, "steps")
                )
            result["rest"][str(m)].setdefault("paired", {})[a + "-" + b] = difference(delta)
    return result


def check(root):
    report = {}
    control = None
    for kind in ("independent", "coherent"):
        rows = validate(root, kind, SEEDS)
        report[kind] = calculate(rows, SEEDS)
        # Only transitions with a preceding block. The first block is initialization.
        report[kind]["after_switch"] = calculate([r for r in rows if r["block"] > 1], SEEDS)
        driver = [r for r in rows if r["arm"] == "sources" and r["sources"] == 9]
        snapshot = [(r["steps"], r["train_a"], r["train_b"]) for r in driver]
        if control is None:
            control = snapshot
        else:
            assert snapshot == control
        assess = report[kind]["track"] = dict(
            steps=total(driver, "steps"),
            disturbances=total(driver, "pulses"),
            recorded_goals=total(driver, "goals"),
        )
        for k in ("train_a", "train_b"):
            cohort = [r for r in driver if r["part"] == "first" and r["block"] == 1]
            assert len(cohort) == len(SEEDS)
            assess[k] = pct(total(cohort, k), 64 * 729 * len(SEEDS))
    from audit_extra50 import extra

    report["calibration"] = extra(root)
    return report


if __name__ == "__main__":
    cli(check, __file__)
