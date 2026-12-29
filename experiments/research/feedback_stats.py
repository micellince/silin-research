"""Read published integer counts. No ML or numerical package needed."""

import csv
import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8", newline="") as src:
        return [
            {k: int(v) if v.removeprefix("-").isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(src)
        ]


def index(rows, *keys):
    table = {tuple(r[k] for k in keys): r for r in rows}
    assert len(table) == len(rows)
    return table


def group(rows, *keys):
    d = defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return dict(d)


def total(rows, key):
    return sum(r[key] for r in rows)


def pct(num, den):
    assert 0 <= num <= den and den > 0
    return round(100 * num / den, 5)


def difference(diffs):
    """Unit is an independently drawn world. Inputs are paired differences in percentage points."""
    d = list(diffs)
    return dict(
        pairs=len(d),
        delta_pp=round(mean(d), 5),
        median_pp=round(median(d), 5),
        higher=sum(x > 0 for x in d),
        same=sum(x == 0 for x in d),
        lower=sum(x < 0 for x in d),
    )


def verify(check, root, write=False):
    if not __debug__:
        raise RuntimeError("Run without -O")
    result = check(root)
    path = root / "summary.json"
    data = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if write and not path.exists():
        path.write_text(data, encoding="utf-8")
    if path.read_bytes() != data.encode("utf-8"):
        raise ValueError(f"{path} differs from counts")
    return result


def cli(check, filename):
    p = ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path(filename).resolve().parent / "results")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    verify(check, args.dir, args.write)
    print("Recomputed all reported aggregates from raw records in", args.dir)
