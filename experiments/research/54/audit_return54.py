"""Score resumed conversations on the original integer outcomes."""

from itertools import product

from audit54 import difference, group, index, pct, read, total

WORLDS = ("same", "reverse", "mixed", "drift")
ARMS = ("flat", "stay", "p05", "p25", "p50", "reset", "mix")
SECTIONS = ("idle", "tail", "first", "adapt", "recover", "late")
SEEDS = tuple(range(5433, 5465))


def validate(root, seeds=SEEDS):
    rows = []
    for s in seeds:
        data = read(root / "return", str(s))
        table = index(data, "episode", "world", "section", "arm")
        assert set(table) == set(product(range(1, 25), WORLDS, SECTIONS, ARMS))
        for (e, k, b, a), r in table.items():
            assert 0 <= r["confident"] <= r["n"] and r["seed"] == s
            assert 0 <= r["hit"] <= r["n"] and 0 <= r["loss"] <= 2302586 * r["n"]
            assert r["switched"] == table[e, k, "first", "flat"]["switched"] in (0, 1)
            if k in WORLDS[:2]:
                assert r["switched"] == int(k == "reverse")
            assert r["n"] == table[e, "same", b, "flat"]["n"]
            assert r["span"] == table[e, "same", "idle", "flat"]["span"]
            assert {
                "idle": 16 <= r["n"] <= 160,
                "tail": r["n"] == 32,
                "first": r["n"] == 1,
                "adapt": r["n"] == 15,
                "recover": r["n"] == 48,
                "late": 16 <= r["n"] <= 112,
            }[b]
            if e == 1 and b in ("idle", "tail"):
                assert all(r[m] == table[e, "same", b, a][m] for m in ("hit", "loss", "confident"))
        for v in group(data, "episode", "world", "arm").values():
            assert total(v, "n") == v[0]["span"]
        rows.extend(data)
    return rows


def calculate(rows):
    out = {}
    for (world, part), data in group(rows, "world", "section").items():
        d = out.setdefault(world, {})[part] = {}
        by = group(data, "arm", "seed")
        for (a,), v in group(data, "arm").items():
            n = total(v, "n")
            rec = d[a] = dict(
                steps=n,
                switched=total(v, "switched"),
                hit=pct(total(v, "hit"), n),
                confident=pct(total(v, "confident"), n),
                nll=round(total(v, "loss") / 1e6 / n, 7),
            )
            for other in ("stay", "flat"):
                rec["minus_" + other] = difference(
                    100 * (total(seg, "hit") - total(by[other, s], "hit")) / total(seg, "n")
                    for (s,), seg in group(v, "seed").items()
                )
            if world == "drift" and part == "adapt":
                rec["stages"] = [
                    pct(total(seg, "hit"), total(seg, "n"))
                    for _, seg in sorted(
                        group([{**r, "stage": (r["episode"] - 1) // 8} for r in v], "stage").items()
                    )
                ]
    return out


def check_return(root):
    rows = validate(root)
    unique = [r for r in rows if r["world"] == "same" and r["arm"] == "flat"]
    return {"transitions": len(SEEDS) * 1024 + total(unique, "n"), "scores": calculate(rows)}
