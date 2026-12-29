"""A conservative action count and paired seed intervals for selected comparisons in 46-57."""

import csv
import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "research"
OUT = ROOT / "feedback-effects.json"
DRAWS = 20000


def rows(n, pattern):
    paths = sorted((ROOT / str(n) / "results").glob(pattern))
    if not paths:
        raise FileNotFoundError((n, pattern))
    for f in paths:
        with f.open(encoding="utf-8", newline="") as source:
            yield from csv.DictReader(source)


def length(r):
    return int(r["end"]) - int(r["begin"]) + 1


def execution_counts():
    # Physical traces count once. No matched replays, passive readers, grid sites,
    # counterfactual probes, verification reruns, or shadow hypotheses.
    def take(n, files, metric, **condition):
        measure = metric if callable(metric) else lambda r: int(r[metric])
        return sum(
            measure(r)
            for f in files.split()
            for r in rows(n, f)
            if all(r[k] == v for k, v in condition.items())
        )

    values = {
        46: take(46, "live.csv intervention.csv novel.csv noise.csv", "turns"),
        47: take(47, "*-live.csv restart/*-live.csv", "width"),
        48: take(48, "*-live.csv split/*-live.csv", "width"),
        49: take(
            49,
            "field/*.csv code/*.csv both/*.csv independent/*.csv adapt/*/*.csv",
            "count",
            mode="live",
        )
        + take(49, "trust/*.csv", length)
        + 24 * 1024,
        # Only the main shared episodes. Exclude training, forks and the extra calibration test.
        50: take(50, "coherent/*.csv independent/*.csv", "steps", arm="sources", sources="9"),
        51: take(51, "counts-*.csv", "count", arm="fixed")
        + take(51, "clocks/*.csv", "n", arm="fixed")
        + take(51, "transfer/*-held.csv", "n"),
        52: take(52, "[0136]/*.csv skew/*/*.csv", length, arm="plain"),
        53: sum(
            length(r)
            for f in ("split/*.csv", "active/*/*.csv")
            for r in rows(53, f)
            if r["arm"] == r["driver"]
        ),
        54: len({r["seed"] for r in rows(54, "outcomes/*.csv")}) * 5184
        + take(54, "return/*.csv", "span", arm="flat", section="first", world="same")
        + 32 * 1024,
        55: take(55, "run/*.csv maps/*.csv", length) + (32 + 24) * 1024,
        56: sum(length(r) for r in rows(56, "walk/*.csv") if r["case"] != "decoy")
        + take(56, "clues/*.csv", "n")
        + take(56, "silence/*.csv", length)
        + (32 + 24 + 32) * 512,
        57: take(57, "hidden/*.csv align/*.csv surprise/*.csv return/*.csv split/*.csv sign/*.csv", length)
        + (32 + 64 + 32 * 3 + 32 * 2 + 32 + 32) * 512,
    }
    assert list(values.values())[:8] == [
        13760000,
        69120000,
        82944000,
        10469376,
        394542,
        32505856,
        393216,
        688128,
    ]
    assert [values[n] for n in (54, 55, 56)] == [388686, 1449984, 2928640]
    assert values[57] == 802816 + 557056 + 835584 + 819200 + 606208 + 606208
    return {"lower_bound": sum(values.values()), "included": values}


def effect(data, num, den, a, b, expected):
    # Compare the same independent seed, even when a trace is evaluated many ways.
    units = defaultdict(lambda: [0, 0])
    for arm, r in data:
        if arm not in (a, b):
            continue
        v = units[arm, int(r["seed"])]
        v[0] += int(r[num])
        v[1] += den(r)
    ids = sorted({s for _, s in units})
    assert len(ids) == expected and len(units) == 2 * expected
    diffs = []
    for seed in ids:
        x, u = units[a, seed]
        y, v = units[b, seed]
        assert 0 <= x <= u == v and 0 <= y <= v and u > 0
        diffs.append(100 * (x - y) / u)
    return interval(a, b, diffs)


def interval(a, b, values):
    n = len(values)
    assert n in (24, 32, 48, 64)
    # Identical index draws for comparisons on the same seeds.
    rng = Random(461256 + n)
    draws = sorted(sum(rng.choices(values, k=n)) / n for _ in range(DRAWS))
    lo, hi = draws[DRAWS // 40 - 1], draws[-DRAWS // 40 - 1]
    return dict(
        left=a,
        right=b,
        seeds=n,
        delta_pp=round(mean(values), 5),
        percentile95_pp=[round(lo, 5), round(hi, 5)],
        higher=sum(x > 0 for x in values),
        ties=values.count(0),
        lower=sum(x < 0 for x in values),
        paired_pp=[round(v, 5) for v in values],
    )


def estimates():
    out = {}

    def compare(n, key, files, select, value, den, a, b, m, label="arm"):
        subset = ((r[label], r) for f in files.split() for r in rows(n, f) if select(r))
        out[f"{n}-{key}"] = effect(subset, value, den, a, b, m)

    compare(
        46,
        "switch-grid",
        "live.csv",
        lambda r: r["phase"] == "switch",
        "grid_64",
        lambda _: 64 * 9,
        "online",
        "planned",
        32,
    )
    compare(
        47,
        "repeat-first64",
        "repeat-live.csv",
        lambda r: int(r["block"]) >= 3,
        "goal64",
        lambda _: 64,
        "bank",
        "blend",
        48,
    )
    compare(
        48,
        "matched-first64",
        "mixed-matched.csv",
        lambda r: int(r["block"]) >= 3,
        "early_grid",
        lambda _: 64 * 9,
        "gate",
        "prior",
        48,
    )
    compare(
        49,
        "return-first128",
        "adapt/field/*.csv",
        lambda r: r["mode"] == "live" and r["phase"] == "3" and int(r["end"]) <= 128,
        "observed",
        lambda r: 729 * int(r["count"]),
        "restore",
        "reset",
        24,
    )
    compare(
        50,
        "steady-wrong",
        "coherent/*.csv",
        lambda r: r["part"] == "rest" and r["sources"] == "729",
        "mistakes",
        lambda r: int(r["steps"]),
        "limit",
        "sources",
        32,
    )
    compare(
        51,
        "lag3-switch",
        "counts-20.csv",
        lambda r: r["phase"] == "3" and r["world"] == "switch" and int(r["end"]) <= 64,
        "right",
        lambda r: int(r["count"]),
        "fluid",
        "only",
        64,
    )
    compare(
        52,
        "three-signals",
        "3/*.csv",
        lambda r: r["begin"] == "1537",
        "hit",
        lambda r: length(r) * 729,
        "balance",
        "plain",
        24,
    )
    compare(
        53,
        "active-goal",
        "active/split/*.csv active/vote/*.csv",
        lambda r: r["driver"] == r["arm"] and int(r["begin"]) in (1025, 2561, 3585),
        "goal",
        length,
        "split",
        "vote",
        24,
    )
    v = defaultdict(int)
    for r in rows(54, "probes/*.csv"):
        if r["world"] == "noise" and r["gap"] == "4096" and r["arm"] == "keep":
            v[int(r["seed"])] += int(r["own"]) - int(r["swap"])
    assert len(v) == 32
    out["54-conditional-probe"] = interval(
        "own", "swap", [100 * v[s] / (2 * 729 * 3) for s in sorted(v)]
    )
    for case in ("return", "reverse"):
        compare(
            54,
            case,
            "outcomes/*.csv",
            lambda r, case=case: (
                r["world"] == "noise" and r["section"] == "adapt" and r["condition"] == case
            ),
            "hit",
            lambda r: int(r["n"]),
            "keep",
            "flat",
            32,
        )
    for case in ("same", "reverse", "mixed", "drift"):
        compare(
            54,
            "repeated-" + case,
            "return/*.csv",
            lambda r, case=case: r["world"] == case and r["section"] == "adapt",
            "hit",
            lambda r: int(r["n"]),
            "mix",
            "flat",
            32,
        )
    for case in ("rotate", "unrelated", "stable", "merge"):
        compare(
            55,
            case,
            "run/*.csv",
            lambda r, case=case: r["case"] == case and r["begin"] == "513",
            "goal",
            length,
            "rows",
            "sent",
            32,
        )
    compare(
        55,
        "early-rotate",
        "run/*.csv",
        lambda r: r["case"] == "rotate" and r["begin"] == "2",
        "goal",
        length,
        "routes",
        "rows",
        32,
    )
    for case in ("same", "decoy", "switch", "absent"):
        compare(
            56,
            "next-" + case,
            "walk/*.csv",
            lambda r, case=case: r["case"] == case and r["begin"] == "1537",
            "goal",
            length,
            "both",
            "blind",
            32,
        )
    for q in ("2", "20"):
        for case in ("same", "decoy"):
            for a in ("motion", "merged", "sparse"):
                compare(
                    56,
                    f"{q}-{case}-vs-{a}",
                    "clues/*.csv",
                    lambda r, case=case, q=q: (
                        r["rate"] == q and r["case"] == case and r["begin"] == "1537"
                    ),
                    "goal",
                    lambda r: int(r["n"]),
                    "mix",
                    a,
                    24,
                )
    for case in ("correct", "rare", "unrelated"):
        for a in ("approve", "skip"):
            compare(
                56,
                f"silence-{case}-vs-{a}",
                "silence/*.csv",
                lambda r, case=case: r["case"] == case and r["begin"] == "1537",
                "goal",
                length,
                "uncertain",
                a,
                32,
            )
    def study57(folder, case, start, a, b, n=32, metric="goal"):
        compare(
            57,
            f"{folder}-{case}-{start}-{a}-vs-{b}-{metric}",
            folder + "/*.csv",
            lambda r: r["case"] == case and (start == "all" or int(r["begin"]) == start),
            metric,
            length,
            a,
            b,
            n,
        )

    for step in (513, 1537):
        for measure in ("goal", "match"):
            study57("hidden", "note", step, "residual", "raw", metric=measure)
        study57("hidden", "note", step, "residual", "known")
        for a, b in (("brief", "base"), ("always", "base"), ("brief", "shuffle")):
            study57("align", "note", step, a, b, 64)
    for case in ("clean", "dual"):
        study57("hidden", case, 1537, "residual", "raw")
    for case in ("rate0", "rate2", "rate20"):
        study57("surprise", case, 1537, "observed", "residual")
    for case in ("rate0", "rate20"):
        for step in (2049, 2561, "all"):
            study57("return", case, step, "history", "observed")
            study57("return", case, step, "fast", "history")
    for case in ("stable", "moved"):
        for step in (1537, 2049, 2561, "all"):
            study57("split", case, step, "split", "observed")
            study57("split", case, step, "split", "locked")
    for case in ("steady", "reverse"):
        for step in (1537, 2049, 2561, "all"):
            study57("sign", case, step, "direction", "observed")
            study57("sign", case, step, "direction", "split")
    return out


def main():
    p = ArgumentParser()
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = {"counts": execution_counts(), "bootstrap_draws": DRAWS, "comparisons": estimates()}
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if a.write and not OUT.exists():
        OUT.write_text(content, encoding="utf8")
    if content.encode() != OUT.read_bytes():
        raise ValueError("published paired contrasts differ")
    print(
        len(result["comparisons"]),
        "paired comparisons, counted",
        result["counts"]["lower_bound"],
        "actions",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
