"""Independent count checks. No simulator imports or numerical dependencies."""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_stats import cli, group, index, pct, read, total
finally:
    sys.path.pop(0)

ENDS = (64, 512, 1024, 1088, 1536, 2048)
LONG = tuple(t + v for t in (0, 1024, 2048) for v in (64, 256, 512, 1024))
BATCH = {
    "hidden": (5701, 32, ("note", "clean", "dual"), ("raw", "residual", "known", "blind")),
    "align": (5801, 64, ("note",), ("base", "shuffle", "brief", "always")),
    "surprise": (5901, 32, ("rate0", "rate2", "rate20"), ("raw", "residual", "observed", "exact")),
    "return": (6001, 32, ("rate0", "rate20"), ("residual", "observed", "history", "fast")),
    "split": (6101, 32, ("stable", "moved"), ("observed", "split", "locked")),
    "sign": (6201, 32, ("steady", "reverse"), ("observed", "split", "direction")),
}
KEYS = ("goal", "other", "match", "foil", "blank", "guess", "edits")
HEAD = {"seed", "case", "arm", "begin", "end", *KEYS}


def read_batch(path, kind):
    start, count, cases, arms = BATCH[kind]
    ends = LONG if kind in ("return", "split", "sign") else ENDS
    cuts = {(ends[i - 1] if i else 0) + 1: end for i, end in enumerate(ends)}
    folder = path / kind
    files = {str(n) for n in range(start, start + count)}
    assert {p.stem for p in folder.glob("*.csv")} == files
    records = []
    for number in sorted(files):
        rows = read(folder, number)
        lookup = index(rows, "case", "arm", "begin")
        assert set(lookup) == set(product(cases, arms, cuts))
        for (c, a, t), r in lookup.items():
            cols = set(HEAD)
            if kind == "sign":
                cols.add("zero_sign")
                assert 0 <= r["zero_sign"] <= 96
                if a != "direction":
                    assert r["zero_sign"] == 0
                assert r["edits"] == lookup["steady", "observed", t]["edits"]
                if t <= 1024:
                    assert all(r[k] == lookup["steady", a, t][k] for k in KEYS + ("zero_sign",))
            if kind == "align":
                cols.update(("distinct", "quality", "initial_distinct", "initial_quality"))
                for key in ("initial_distinct", "initial_quality"):
                    assert r[key] == lookup[c, a, 1][key]
                    if a == "brief":
                        assert r[key] == lookup[c, "always", t][key]
                for key in ("initial_quality", "quality"):
                    assert 0 <= r[key] <= 1000000
                for key in ("initial_distinct", "distinct"):
                    assert 0 <= r[key] <= 2
            assert set(r) == cols and r["seed"] == int(number) and r["end"] == cuts[t]
            n = r["n"] = cuts[t] - t + 1
            assert all(0 <= r[k] <= n for k in KEYS)
            assert r["match"] + r["foil"] + r["blank"] <= n
            if kind == "hidden":
                if a == "blind":
                    assert r["blank"] == n
                if a == "known":
                    assert r["match"] + r["blank"] == n
                if a in ("blind", "known"):
                    assert all(r[k] == lookup["clean", a, t][k] for k in KEYS)
            if kind in ("return", "split", "sign"):
                assert r["goal"] + r["other"] <= n
            if kind == "split":
                assert r["edits"] == lookup["stable", "observed", t]["edits"]
                if t <= 1024:
                    assert all(r[k] == lookup["stable", a, t][k] for k in KEYS)
                if a == "locked":
                    assert r["match"] in (0, n) and r["foil"] in (0, n)
                    if t <= 1024 or t > 2048:
                        assert r["match"] * 64 == n * lookup[c, a, 1]["match"]
            if c == "rate0":
                assert r["edits"] == 0
                if a == "exact":
                    assert r["blank"] == n
            if t <= 1024 or kind in ("surprise", "return"):
                assert r["edits"] == lookup[c, arms[0], t]["edits"]
            if c == "rate2":
                assert r["edits"] <= lookup["rate20", a, t]["edits"]
        records.extend(rows)
    return records


def describe(rows, kind):
    n = total(rows, "n")
    out = {"steps": n, **{k: pct(total(rows, k), n) for k in KEYS}}
    if kind == "sign":
        out["max_zero_signs"] = max(r["zero_sign"] for r in rows)
    if kind == "align":
        for prefix in ("initial_", ""):
            out[prefix + "distinct_of_128"] = total(rows, prefix + "distinct")
            out[prefix + "top1"] = pct(total(rows, prefix + "quality"), len(rows) * 1000000)
    return out


def probes(root, coarse):
    origin, count, cases, arms = BATCH["split"]
    starts = tuple(range(1, 3073, 32))
    lookup = index(coarse, "seed", "case", "arm", "begin")
    extra = ("paired1", "changed1", "selected1", "paired64", "changed64")
    data = []
    folder = root / "probe"
    assert {p.stem for p in folder.glob("*.csv")} == {str(s) for s in range(origin, origin + count)}
    for s in range(origin, origin + count):
        records = read(folder, str(s))
        fixed = index(records, "case", "arm", "begin")
        assert set(fixed) == set(product(cases, arms, starts))
        for (_, a, t), r in fixed.items():
            assert set(r) == HEAD | set(extra)
            assert r["seed"] == s and r["end"] == t + 31
            assert r["paired1"] == 32 - int(t == 1)
            assert r["paired64"] == (0 if t < 65 else 32)
            assert 0 <= r["changed1"] <= r["selected1"] <= r["paired1"]
            assert 0 <= r["changed64"] <= r["paired64"]
            assert r["goal"] + r["other"] <= 32
            assert r["match"] + r["foil"] + r["blank"] <= 32
            assert all(0 <= r[k] <= 32 for k in KEYS)
            if t <= 1024:
                assert all(r[k] == fixed["stable", a, t][k] for k in KEYS + extra)
        for c, a, t in product(cases, arms, (1,) + tuple(z + 1 for z in LONG[:-1])):
            original = lookup[s, c, a, t]
            segment = [fixed[c, a, u] for u in range(t, original["end"] + 1, 32)]
            assert all(total(segment, k) == original[k] for k in KEYS)
        data.extend(records)
    out = {}
    for (case,), part in group(data, "case").items():
        d = out[case] = {}
        for lo, hi in [(1, 3072), (1025, 1088), (2049, 2112), (2561, 3072)]:
            frame = d[f"{lo}-{hi}"] = {}
            for (arm,), rows in group(part, "arm").items():
                active = [r for r in rows if lo <= r["begin"] <= hi]
                rec = {k: total(active, k) for k in extra}
                rec["one_step"] = pct(rec["changed1"], rec["paired1"])
                rec["many_steps"] = pct(rec["changed64"], rec["paired64"])
                frame[arm] = rec
    return out


def check(root):
    output = {}
    for name, (_, count, _, _) in BATCH.items():
        rows = read_batch(root, name)
        d = output[name] = {}
        for (case,), records in group(rows, "case").items():
            parts = d[case] = {}
            for (b, e), p in group(records, "begin", "end").items():
                parts[f"{b}-{e}"] = {}
                for (a,), g in group(p, "arm").items():
                    assert len(g) == count
                    parts[f"{b}-{e}"][a] = describe(g, name)
            if name in ("return", "split", "sign"):
                parts["1-3072"] = {
                    a: describe(v, name) for (a,), v in group(records, "arm").items()
                }
        if name == "split":
            output["probe"] = probes(root, rows)
    return output


if __name__ == "__main__":
    cli(check, __file__)
