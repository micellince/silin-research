"""Shared, deterministic output for synthetic feedback studies."""

import csv
import io
from pathlib import Path


def write(path, rows):
    rows = iter(rows)
    first = next(rows)
    file = io.StringIO(newline="")
    writer = csv.DictWriter(file, list(first), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)
    data = file.getvalue().encode("utf8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"{path} differs. Use a new output folder.")
    else:
        path.write_bytes(data)
