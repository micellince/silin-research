"""Measure the frozen output map. No fitting, no third-party model access."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from cubes import SEEDS, TASKS, build, t
from exchange45 import read_protocol
from recheck45 import ALL, METHODS
from score45 import HERE, save, symbols


@t.no_grad()
def diagnose(primary, models, output):
    table = []
    for seed, mode, method, task in product(ALL, ("given", "found"), METHODS, TASKS):
        if seed in SEEDS and mode == "given" and method == "straight":
            p = primary / f"{seed}-{mode}-{task}.pt"
        else:
            p = models / f"{seed}-{mode}-{task}-{method}.pt"
        item = t.load(p, map_location="cpu", weights_only=True)
        assert (item["seed"], item["mode"], item.get("method", "straight"), item["task"]) == (
            seed,
            mode,
            method,
            task,
        )
        net = build(seed, "given").eval()
        assert t.equal(net.given, item["state"]["given"])
        net.load_state_dict(item["state"])
        y = symbols(read_protocol(net.outer).flatten() - 1)
        table.append(dict(seed=seed, mode=mode, method=method, task=task, readout=y))
    save(output, {"protocol": table})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    opts = ap.parse_args()
    diagnose(opts.primary, opts.models, opts.out)
