"""Recompute rates from integer execution counts, including indistinguishable histories."""

import sys
from itertools import product
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, difference, group, index, pct, read, total
finally:
    sys.path.pop(0)

SEEDS = tuple(range(5101, 5165))
CASES = ("reply", "cue", "lag1", "lag3", "continue", "noise", "switch")
ARMS = ("only", "fixed", "fluid")
CUTS = {1: 1, 2: 16, 17: 64, 65: 512, 513: 1024}
TICKS = (0, 1, 2, 3, 4, 8, 16)
RATES = (0, 2, 20, 250)


def validate(root, q):
    rows = read(root, f"counts-{q}")
    d = index(rows, "seed", "world", "phase", "begin", "arm")
    assert set(d) == set(product(SEEDS, CASES, (1, 2, 3, 4), CUTS, ARMS))
    for (s, name, b, i, a), r in d.items():
        n = CUTS[i] - i + 1
        assert r["source"] == (("reply", "cue", "lag3", "reply")[b - 1] if name == "switch" else name)
        assert r["count"] == n and r["end"] == CUTS[i] and r["per1000"] == q
        assert 0 <= r["changes"] == d[s, "reply", b, i, "only"]["changes"] <= n
        assert 0 <= r["right"] <= n and 0 <= r["nll"] <= 2995733 * n and 0 <= r["alt"] <= 2 * n
        assert (
            sum(r[k] for k in ("yes", "no", "unknown")) == n
            and min(r[k] for k in ("yes", "no", "unknown")) >= 0
        )
        assert 0 <= r["confidence"] <= n * 10**6
        if a == "only":
            assert r["yes"] == n
        if name == "noise":
            assert r["alt"] == 0
        if name == "switch" and b == 1:
            assert all(r[k] == d[s, "reply", b, i, a][k] for k in r if k != "world")
        if q == 0:
            assert not r["changes"]
            if name == "cue":
                other = d[s, "reply", b, i, a]
                assert all(r[k] == other[k] for k in r if k not in ("world", "source", "alt"))
                assert r["alt"] + other["alt"] <= 2 * n
    ev = read(root, f"events-{q}")
    en = index(ev, "seed", "world", "deviations", "arm")
    assert set(en) == set(product(SEEDS, CASES[:2], TICKS, ARMS))
    changes = {
        s: total(v, "changes")
        for (s,), v in group(
            [r for r in rows if r["world"] == "reply" and r["arm"] == "fixed"], "seed"
        ).items()
    }
    for (s, name, m, a), r in en.items():
        assert r["step"] == en[s, "reply", m, "fixed"]["step"] and r["per1000"] == q
        assert r["observed"] in (0, 1) and min(r["yes"], r["no"], r["confidence"]) >= 0
        assert 0 <= r["yes"] + r["no"] <= r["observed"] and r["confidence"] <= 10**6 * r["observed"]
        if m:
            assert r["observed"] == int(changes[s] >= m)
        if r["observed"]:
            assert max(m, 1) <= r["step"] <= 4096
            if m > 1:
                assert r["step"] > en[s, name, TICKS[TICKS.index(m) - 1], a]["step"]
        else:
            assert not r["step"]
    return rows, ev


def measure(v):
    n = total(v, "count")
    out = dict(
        steps=n,
        deviations=total(v, "changes"),
        observed=pct(total(v, "right"), n),
        alternative=pct(total(v, "alt"), 2 * n) if v[0]["world"] != "noise" else None,
        loss=round(total(v, "nll") / n / 1e6, 6),
        mean_reply=round(total(v, "confidence") / n / 1e4, 5),
    )
    out.update({k: pct(total(v, k), n) for k in ("yes", "unknown", "no")})
    return out


def calculate(rows, ev):
    ans = {}
    for (world, b), v in group(rows, "world", "phase").items():
        rec = ans.setdefault(world, {})[str(b)] = {}
        for label, part in [
            ("early", [r for r in v if r["end"] <= 64]),
            ("late", [r for r in v if r["begin"] == 513]),
        ]:
            table = rec[label] = {a: measure(z) for (a,), z in group(part, "arm").items()}
            keyed = group(part, "arm", "seed")
            pairs = table["paired"] = {}
            for a, c in [("fixed", "only"), ("fluid", "only"), ("fluid", "fixed")]:
                for k, factor in [("right", 1), ("alt", 2)]:
                    if world == "noise" and k == "alt":
                        continue
                    pairs[f"{a}-{c}-{k}"] = difference(
                        100
                        * (total(keyed[a, s], k) - total(keyed[c, s], k))
                        / (factor * total(keyed[a, s], "count"))
                        for s in SEEDS
                    )
    event = ans["events"] = {}
    for (world, m, a), v in group(ev, "world", "deviations", "arm").items():
        ok = [r for r in v if r["observed"]]
        yes = total(ok, "yes")
        no = total(ok, "no")
        event.setdefault(world, {}).setdefault(str(m), {})[a] = dict(
            n=len(ok),
            yes=yes,
            no=no,
            unclear=len(ok) - yes - no,
            median=median(r["step"] for r in ok) if ok else None,
        )
    return ans


def check(root):
    from audit_clock51 import check_clock
    from audit_transfer51 import check_transfer

    return {
        **{str(q): calculate(*validate(root, q)) for q in RATES},
        "clocks": check_clock(root),
        "transfer": check_transfer(root),
    }


if __name__ == "__main__":
    cli(check, __file__)
