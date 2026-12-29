"""Re-count every case and swap from CSV. Standard library only."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path
from statistics import median

from auditloop45 import check_all

ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(4501, 4533))
TYPES = ("move", "sum", "late", "return")
MODE = ("given", "learn", "found")
METHOD = ("straight", "marginal")
CELLS = tuple(x * 81 + y * 9 + z for x, y, z in product((0, 4, 8), repeat=3))
TRITS = "NZP"
FACES = list(product((-1, 0, 1), repeat=3))
CORNERS = list(product((-1, 1), repeat=3))
SPAN = list(product(range(-2, 3), repeat=3))
SIGNALS = list(product((-1, 0, 1), (-1, 0, 1), (1, -1)))
PERMS = ["".join(x) for x in permutations(TRITS)]


def answers(task):
    result = ""
    for a, b, q in SIGNALS:
        if task == "sum":
            s = {-2: 1, -1: -1, 0: 0, 1: 1, 2: -1}[a + b]
        elif task == "move":
            s = a
        else:
            s = a if q == 1 else b
        result += TRITS[s + 1]
    return result


def limit():
    # Try every possible decoder table for a single 3-state message. For each
    # input pair grant the encoder its BEST message, even if the model did worse.
    pairs = list(product(TRITS, repeat=2))
    out = []
    for codes in product(pairs, repeat=3):
        correct = [max((a == i) + (b == j) for i, j in codes) for a, b in pairs]
        out.append((sum(correct), correct.count(2)))
    assert len(out) == 729 and max(out) == (12, 3)
    for offset in CORNERS:
        a = {tuple(v % 9 for v in d) for d in FACES}
        b = {tuple((2 * x + y) % 9 for x, y in zip(offset, d)) for d in FACES}
        assert a & b == {tuple(z % 9 for z in offset)}
    return dict(tables=len(out), max_hits=max(x for x, y in out), max_both=max(y for x, y in out))


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def records(folder, name):
    grouped = defaultdict(list)
    for prefix in ("", "extra-"):
        for r in read(folder / (prefix + name + ".csv")):
            key = int(r["seed"]), r["mode"], r.get("method", "straight"), r["task"]
            primary = key[0] < 4517 and key[1] != "found" and key[2] == "straight"
            assert primary == (prefix == "")
            grouped[key].append(r)
    assert set(grouped) == set(product(SEEDS, MODE, METHOD, TYPES))
    return grouped


def tally(rows, task):
    assert len(rows) == 27 and set(int(r["site"]) for r in rows) == set(CELLS)
    aim = answers(task)
    out = Counter()
    for r in rows:
        for k in ("prediction", "bridge", "cut", "opposite", "only"):
            assert len(r[k]) == 18 and set(r[k]) <= set(TRITS)
        v = r["prediction"]
        wins = [v[i] == aim[i] for i in range(18)]
        paired = sum(wins[i] and wins[i + 1] for i in range(0, 18, 2))
        assert all(r["cut"][j::2] == r["cut"][j] * 9 for j in (0, 1))
        if task != "return":
            assert r["bridge"][::2] == r["bridge"][1::2] and v == r["opposite"]
            for j in (0, 1):
                # A single symbol with the surrounding inputs fixed. The
                # same symbol and query must always give the same answer.
                assert len(set(zip(r["bridge"][j::2], v[j::2]))) <= len(set(r["bridge"][j::2]))
        if task == "late":
            assert sum(wins) <= 12 and paired <= 3
        out["backgrounds"] += 1
        out["hits"] += sum(wins)
        out["both"] += paired
        out["all18"] += int(sum(wins) == 18)
        out["cut"] += sum(a == b for a, b in zip(aim, r["cut"]))
        out["only"] += sum(a == b for a, b in zip(aim, r["only"]))
        out["opposite"] += sum(a == b for a, b in zip(aim, r["opposite"]))
        out["change_code"] += sum(a != b for a, b in zip(r["bridge"][::2], r["bridge"][1::2]))
        for i in range(0, 18, 2):
            different = SIGNALS[i][0] != SIGNALS[i][1]
            if different:
                out["both_distinct"] += int(wins[i] and wins[i + 1])
                out["flips_distinct"] += int(v[i] != v[i + 1])
            if aim[i] == aim[i + 1]:
                out["false_flips"] += int(v[i] != v[i + 1])
    assert out["cut"] == 162
    out["perfect"] = int(out["hits"] == 486)
    return out


def verify_search(folder):
    stats = {}
    items = {}
    for r in read(folder / "search.csv"):
        k = (int(r["seed"]), r["task"])
        assert k not in items
        items[k] = r
        assert int(r["true"]) == SPAN.index(tuple(2 * v for v in CORNERS[(k[0] - 4501) % 8]))
        assert int(r["true"]) == int(r["found"]) and int(r["ties"]) == 1
        assert int(r["train"]) == int(r["held"]) == 5832
        assert 0 <= int(r["null_train"]) <= 5832 and 0 <= int(r["null_held"]) <= 5832
    assert set(items) == set(product(SEEDS, TYPES))
    for s in SEEDS:
        assert dict(items[s, "late"], task="return") == items[s, "return"]
    # late and return generate the exact same rule. Count it only once.
    for name, seeds in [("first", SEEDS[:16]), ("repeat", SEEDS[16:])]:
        subset = [items[s, k] for s, k in product(seeds, TYPES[:3])]
        stats[name] = dict(
            runs=len(subset),
            total=len(subset) * 5832,
            **{
                k: sum(int(r[k]) for r in subset) for k in ("train", "held", "null_train", "null_held")
            },
        )
    return stats


def verify_swaps(folder, models, truth):
    rows = {}
    for r in read(folder / "swap.csv"):
        i, j = int(r["donor"]), int(r["receiver"])
        assert (i, j) not in rows
        rows[i, j] = r
    stats = {}
    for name, seeds in [("first", SEEDS[:16]), ("repeat", SEEDS[16:])]:
        good = set()
        for i in seeds:
            k = i, "given", "straight", "move"
            if models[k]["perfect"]:
                good.add(i)
            row = rows[i, i]
            assert all(row["inside"] == v["bridge"][::2] for v in truth[k])
            assert int(row["before"]) * 27 == models[k]["hits"]
            assert row["perm"] == TRITS
        for i, j in product(seeds, repeat=2):
            r = rows[i, j]
            a, b = rows[i, i]["inside"], rows[j, j]["inside"]
            c = rows[j, j]["outside"]
            assert r["inside"] == a and r["outside"] == c and len(a) == 9 and len(c) == 6
            renamed = {p: "".join(p[TRITS.index(x)] for x in a) for p in PERMS}
            agreements = {p: sum(x == y for x, y in zip(seq, b)) for p, seq in renamed.items()}
            perm = max(PERMS, key=agreements.__getitem__)
            assert r["perm"] == perm
            for field, p in [("before", TRITS), ("after", perm)]:
                guess = "".join(c[2 * TRITS.index(z) : 2 * TRITS.index(z) + 2] for z in renamed[p])
                score = sum(x == y for x, y in zip(guess, answers("move")))
                assert score == int(r[field])
                frame = int(r["frame_" + field])
                assert (
                    0 <= frame <= 729 and (score != 18 or frame == 729) and (score != 0 or frame == 0)
                )

        def totals(group):
            recs = [rows[i, j] for i, j in product(group, repeat=2) if i != j]
            return dict(
                models=len(group),
                different_codes=len({rows[i, i]["inside"] for i in group}),
                pairs=len(recs),
                before=dict(Counter(str(r["before"]) for r in recs)),
                after=dict(Counter(str(r["after"]) for r in recs)),
                frames_before=sum(int(r["frame_before"]) for r in recs),
                frames_after=sum(int(r["frame_after"]) for r in recs),
            )

        stats[name] = dict(selected=totals(good), all=totals(seeds))
    assert len(rows) == 512
    return stats


def protocol(folder, truth):
    totals = defaultdict(Counter)
    seen = set()
    for r in read(folder / "protocol.csv"):
        task = r["task"]
        key = int(r["seed"]), r["mode"], r["method"], task
        assert key not in seen
        seen.add(key)
        rows = truth[key]
        messages = {v["bridge"] for v in rows}
        assert len(messages) == 1
        signals = messages.pop()
        receiver = r["readout"]
        assert len(receiver) == 6 and set(receiver) <= set(TRITS)
        gold = answers(task)
        guesses = "".join(receiver[2 * TRITS.index(z) + i % 2] for i, z in enumerate(signals))
        assert all(v["prediction"] == guesses == v["only"] for v in rows)
        # Group by every distinction still available at the receiving end.
        groups = defaultdict(Counter)
        for i, z in enumerate(signals):
            groups[z, i % 2][gold[i]] += 1
        new_outer = sum(max(group.values()) for group in groups.values())
        if task == "return":
            # The sender now sees the query as well as a and b.
            new_inner = sum(int(gold[i] in receiver[i % 2 :: 2]) for i in range(18))
        else:
            new_inner = sum(
                max((receiver[j] == gold[i]) + (receiver[j + 1] == gold[i + 1]) for j in (0, 2, 4))
                for i in range(0, 18, 2)
            )
        raw = sum(a == b for a, b in zip(guesses, gold))
        cap = 12 if task == "late" else 18
        assert raw <= new_outer <= cap and raw <= new_inner <= cap
        if raw == cap:
            status = "already"
        elif new_outer == new_inner == cap:
            status = "either"
        elif new_outer == cap:
            status = "outside_only"
        elif new_inner == cap:
            status = "inside_only"
        else:
            status = "neither"
        for prefix in ("all", r["mode"] + "_" + r["method"]):
            rec = totals[prefix + "_" + task]
            rec["total"] += 1
            rec["observed"] += raw
            rec["replace_outside"] += new_outer
            rec["replace_inside"] += new_inner
            rec["limit"] += cap
            rec[status] += 1
            rec["all_six_states"] += int(len(groups) == 6)
    assert seen == set(product(SEEDS, ("given", "found"), METHOD, TYPES))
    return {k: dict(v) for k, v in totals.items()}


def repairs(folder, truth):
    arms = ("frozen", "continue", "outer", "inner", "shuffled")
    rows = {}
    for r in read(folder / "repair.csv"):
        base = (int(r["seed"]), r["mode"], r["method"])
        k = base + (r["arm"],)
        assert k not in rows
        rows[k] = r
    baseline = set(product(SEEDS, ("given", "found"), METHOD))
    fresh = set(product(range(4533, 4549), ("given",), METHOD))
    assert set(rows) == {(*k, arm) for k in baseline | fresh for arm in arms}
    totals = {}
    aim = answers("sum")
    for panel, keys in (("original", baseline), ("fresh", fresh)):
        results = {arm: Counter() for arm in arms}
        for k in keys:
            orig = rows[k + ("frozen",)]
            if k in baseline:
                assert orig["inside"] == truth[k + ("sum",)][0]["bridge"][::2]
            receiver = orig["outside"]
            possible = all(y + y in [receiver[j : j + 2] for j in (0, 2, 4)] for y in TRITS)
            for arm in arms:
                record = rows[k + (arm,)]
                inside, outside = record["inside"], record["outside"]
                assert len(inside) == 9 and len(outside) == 6
                assert set(inside + outside) <= set(TRITS)
                if arm == "outer":
                    assert inside == orig["inside"]
                if arm in ("inner", "shuffled"):
                    assert outside == receiver
                    assert int(record["n"]) == 9
                assert 0 <= int(record["rank"]) <= int(record["n"]) <= 9
                observed = "".join(
                    outside[2 * TRITS.index(z) : 2 * TRITS.index(z) + 2] for z in inside
                )
                hits = sum(x == y for x, y in zip(observed, aim))
                assert hits == int(record["hits"])
                full = hits == 18
                was = orig["hits"] == "18"
                free, teacher = int(record["free"]), int(record["fresh"])
                assert 0 <= free <= 729 * 72 and 0 <= teacher <= 729 * 72
                assert (int(record["first"]) == 0) == (free == 729 * 72) and 0 <= int(
                    record["first"]
                ) <= 72
                assert record["pair"] in ("0", "1")
                if full:
                    assert free == teacher == 729 * 72 and int(record["pair"]) == 1
                if arm == "inner" and full:
                    assert possible
                s = results[arm]
                s["count"] += 1
                s["hits"] += hits
                s["perfect"] += int(full)
                s["gained"] += int(full and not was)
                s["lost"] += int(not full and was)
                s["perfect_trajectory"] += int(free == 729 * 72)
                s["free_hits"] += free
                s["fresh_hits"] += teacher
                s["pair_returns"] += int(record["pair"])
                s["receiver_can_succeed"] += int(possible)
                s["receiver_missing_value"] += int(len(set(receiver)) < 3)
                s["receiver_missing_under_cue"] += int(
                    len(set(receiver)) == 3 and any(len(set(receiver[cue::2])) < 3 for cue in (0, 1))
                )
        totals[panel] = {k: dict(v) for k, v in results.items()}
    return totals


def audit(folder):
    upper = limit()
    truth, whole, fit = (records(folder, name) for name in ("truth", "whole", "fit"))
    models = {}
    for key, rows in truth.items():
        seed, mode, method, task = key
        assert len(fit[key]) == 1
        wire = fit[key][0]
        d = FACES.index(CORNERS[(seed - 4501) % 8])
        assert int(wire["direction"]) == d
        assert all(0 <= int(wire[f]) < 27 for f in ("path_in", "path_back", "path_out"))
        for step in (1, 8, 32, 128, 256, 480):
            value = wire["step" + str(step)]
            if mode == "found" and step <= 8:
                assert value == ""
            else:
                assert 0 <= int(value) <= 729
        score = tally(rows, task)
        score["forward_route"] = int(int(wire["path_in"]) == int(wire["path_out"]) == d)
        score["reverse_route"] = int(int(wire["path_back"]) == 26 - d)
        if mode != "learn":
            assert score["forward_route"] and score["reverse_route"]
        frames = whole[key]
        assert len(frames) == 16 and set(int(v["frame"]) for v in frames) == set(range(16))
        for v in frames:
            assert sum(int(v["d" + str(i)]) for i in range(3)) == 729
            assert all(0 <= int(v[k]) <= 729 for k in ("correct", "early", "changed", "z_changed"))
            if task != "return":
                assert v["correct"] == v["early"] and int(v["z_changed"]) == 0
            score["full_hits"] += int(v["correct"])
            score["full_early"] += int(v["early"])
            score["full_perfect"] += int(v["correct"] == "729")
            score["full_code_change"] += int(v["z_changed"])
        models[key] = score

    blocks = {}
    for name, seeds in [("first", SEEDS[:16]), ("repeat", SEEDS[16:])]:
        block = {}
        for mode, method in product(MODE, METHOD):
            entry = {}
            for task in TYPES:
                scores = [models[s, mode, method, task] for s in seeds]
                record = {k: sum(v[k] for v in scores) for k in scores[0]}
                record.update(
                    per_seed=[v["hits"] for v in scores],
                    median=median(v["hits"] for v in scores),
                    half=[sum(e["hits"] for e in scores[i : i + 8]) for i in (0, 8)],
                )
                entry[task] = record
            pairs = [y - x for x, y in zip(entry["late"]["per_seed"], entry["return"]["per_seed"])]
            entry["paired"] = dict(
                gain=sum(x > 0 for x in pairs),
                loss=sum(x < 0 for x in pairs),
                tie=pairs.count(0),
                delta_hits=sum(pairs),
            )
            block[mode + "_" + method] = entry
        blocks[name] = block
    return dict(
        limit=upper,
        per_condition=dict(
            seeds=16,
            items=7776,
            pairs=3888,
            distinct=2592,
            backgrounds=432,
            full_cells=186624,
            full_frames=256,
        ),
        search=verify_search(folder),
        swap=verify_swaps(folder, models, truth),
        blocks=blocks,
        protocol=protocol(folder, truth),
        repair=repairs(folder, truth),
        **check_all(folder, models, read, tally),
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "results")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    report = audit(args.dir)
    file = args.dir / "summary.json"
    if args.write and not file.exists():
        file.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")
    assert json.loads(file.read_text(encoding="utf8")) == report
    for panel, models in report["blocks"].items():
        print(panel, "   hits / 7776 and flawless seeds / 16")
        for label, m in models.items():
            print(
                f"{label:16}",
                *[f"{m[k]['hits']:4} ({m[k]['perfect']:2})" for k in TYPES],
                "gain, loss, tie",
                *[m["paired"][v] for v in ("gain", "loss", "tie")],
            )
        print("swaps", report["swap"][panel]["selected"])
        print("search", report["search"][panel])
    print("loop: fresh hits, self-fed hits, entirely correct trajectories / 32")
    for label, s in report["loop"].items():
        print(label, s["fresh_hits"], s["free_hits"], len(s["complete"]))
    for cohort, res in report["repair"].items():
        print(
            cohort, "whole trajectory successes", {k: v["perfect_trajectory"] for k, v in res.items()}
        )


if __name__ == "__main__":
    main()
