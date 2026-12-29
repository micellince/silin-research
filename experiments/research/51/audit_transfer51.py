"""Check paired histories and the change of clock after the world settles again."""

from itertools import product

from audit51 import difference, group, index, read, total
from audit_clock51 import CUT, NAMES, Q, scores

SEEDS = tuple(range(5229, 5293))
VERSIONS = ("held", "weight", "carry", "sparse")


def validate(root, q):
    data = []
    for arm in VERSIONS:
        v = read(root / "transfer", f"{q}-{arm}")
        assert all(r["arm"] == arm for r in v)
        data.extend(v)
    table = index(data, "seed", "world", "begin", "distinct", "arm")
    assert set(table) == set(product(SEEDS, NAMES, CUT, (0, 1), VERSIONS))
    for (s, k, b, d, a), r in table.items():
        n = r["n"]
        assert n >= 0 and n + table[s, k, b, 1 - d, a]["n"] == CUT[b] - b + 1
        assert r["end"] == CUT[b] and r["per1000"] == q and r["changed"] == d * n
        assert all(r[j] == table[s, k, b, d, "held"][j] for j in ("n", "changed", "turn"))
        assert 0 <= r["turn"] <= n and r["certain"] + r["wrong"] + r["unsure"] == n
        assert min(r[j] for j in ("certain", "wrong", "unsure")) >= 0
        assert 0 <= r["hit"] <= n and 0 <= r["alternate"] <= 2 * n and 0 <= r["nll"] <= 2995733 * n
        assert 0 <= r["error"] <= 10**6 * n
        w = [r["mix_" + j] for j in ("fixed", "turn", "rare", "diverge")]
        assert 0 <= min(w) <= max(w) <= n * 10**6 and abs(sum(w) - n * 10**6) <= 2 * n
        if k == "middle" and b <= 1025:
            assert all(r[j] == table[s, "still", b, d, a][j] for j in r if j != "world")
    return data


def calculate(data):
    def measure(rows):
        return total(rows, "error") / (10**6 * total(rows, "n"))

    out = {}
    for (k,), v in group(data, "world").items():
        d = out[k] = {}
        for tag, lo, hi in [
            ("study", 1025, 16384),
            ("before", 1025, 4096),
            ("inside", 4097, 12288),
            ("after", 12289, 16384),
        ]:
            part = [r for r in v if r["begin"] >= lo and r["end"] <= hi]
            den = group(part, "arm", "seed")
            now = d[tag] = {}
            for (a,), rows in group(part, "arm").items():
                now[a] = scores(rows)
                now[a]["weights"] = {
                    key: round(100 * total(rows, "mix_" + key) / (total(rows, "n") * 10**6), 5)
                    for key in ("fixed", "turn", "rare", "diverge")
                }
                now[a]["minus_held_pp"] = difference(
                    100 * (measure(den[a, s]) - measure(den["held", s])) for s in SEEDS
                )
    return out


def check_transfer(root):
    return {str(q): calculate(validate(root, q)) for q in Q}
