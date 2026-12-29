"""Independent count checks for the elapsed-time and disagreement clocks."""

from itertools import product

from audit51 import difference, group, index, pct, read, total

CLOCKS = ("fixed", "turn", "rare", "diverge", "mix")
NAMES = ("still", "elapsed", "opportunity", "middle")
CUT = {1: 1024, 1025: 4096, 4097: 4160, 4161: 8192, 8193: 12288, 12289: 12352, 12353: 16384}
SEEDS = tuple(range(5165, 5229))
Q = (2, 20, 250)


def validate(root, q):
    data = read(root / "clocks", str(q))
    tab = index(data, "seed", "world", "begin", "distinct", "arm")
    assert set(tab) == set(product(SEEDS, NAMES, CUT, (0, 1), CLOCKS))
    for (s, name, i, d, a), r in tab.items():
        n = r["n"]
        both = CUT[i] - i + 1
        assert r["end"] == CUT[i] and r["per1000"] == q and r["changed"] == d * n
        assert n >= 0 and n + tab[s, name, i, 1 - d, a]["n"] == both
        assert n == tab[s, "still", i, d, "fixed"]["n"]
        assert 0 <= r["turn"] == tab[s, name, i, d, "fixed"]["turn"] <= n
        if name == "still":
            assert r["turn"] in (0, n)
        assert 0 <= r["hit"] <= n and 0 <= r["alternate"] <= 2 * n and 0 <= r["error"] <= n * 10**6
        assert 0 <= r["nll"] <= 2995733 * n
        assert (
            r["certain"] + r["wrong"] + r["unsure"] == n
            and min(r[k] for k in ("certain", "wrong", "unsure")) >= 0
        )
        weights = [r["mix_" + c] for c in CLOCKS[:-1]]
        assert 0 <= min(weights) <= max(weights) <= 10**6 * n
        assert (abs(sum(weights) - 10**6 * n) <= 2 * n) if a == "mix" else not sum(weights)
        if name == "middle" and i <= 1025:
            assert all(r[k] == tab[s, "still", i, d, a][k] for k in r if k != "world")
    return data


def scores(v):
    n = total(v, "n")
    if not n:
        return {"n": 0}
    ans = dict(
        n=n,
        brier=round(total(v, "error") / n / 10**6, 7),
        loss=round(total(v, "nll") / n / 10**6, 7),
        observed=pct(total(v, "hit"), n),
        alt=pct(total(v, "alternate"), 2 * n),
    )
    for k in ("certain", "wrong", "unsure"):
        ans[k] = pct(total(v, k), n)
    if v[0]["arm"] == "mix":
        ans["weights"] = {a: pct(total(v, "mix_" + a), n * 10**6) for a in CLOCKS[:-1]}
    return ans


def calc(data):
    ans = {}
    for (name,), v in group(data, "world").items():
        studied = [r for r in v if r["begin"] > 1024]
        parts = {
            "scored": studied,
            "different": [r for r in studied if r["distinct"]],
            "same": [r for r in studied if not r["distinct"]],
        }
        if name == "middle":
            parts.update(
                {
                    "before": [r for r in studied if r["begin"] == 1025],
                    "inside": [r for r in studied if 4097 <= r["begin"] <= 8193],
                    "after": [r for r in studied if r["begin"] >= 12289],
                }
            )
        result = ans[name] = {}
        for label, part in parts.items():
            res = result[label] = {a: scores(t) for (a,), t in group(part, "arm").items()}
            if label != "scored":
                continue
            u = group(part, "seed", "arm")
            for a in CLOCKS[:-1]:
                res[a]["mix_minus_this_pp"] = difference(
                    100
                    * (total(u[s, "mix"], "error") - total(u[s, a], "error"))
                    / 10**6
                    / total(u[s, a], "n")
                    for s in SEEDS
                )
    return ans


def check_clock(root):
    return {str(q): calc(validate(root, q)) for q in Q}
