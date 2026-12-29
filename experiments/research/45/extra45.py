"""Held-out scores for the follow-up, using the identical hard network at test."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from cubes import MODES, OFFSETS, SEEDS, TASKS, direction, t
from exchange45 import swap_bank
from recheck45 import ALL, METHODS, ROUTES, make_net, prepare
from score45 import HERE, save, truth, truth_inputs, whole


@t.no_grad()
def evaluate(models, primary, folder):
    tables = {k: [] for k in ("extra-fit", "extra-truth", "extra-whole", "search", "swap")}
    for seed in ALL:
        inputs = truth_inputs(seed)
        di = OFFSETS.index(direction(seed))
        for task in TASKS:
            search = prepare(seed, task)
            tables["search"].append(search)
            for mode, method in product(ROUTES, METHODS):
                if seed in SEEDS and mode in MODES and method == "straight":
                    continue
                p = models / f"{seed}-{mode}-{task}-{method}.pt"
                item = t.load(p, map_location="cpu", weights_only=True)
                assert (item["seed"], item["mode"], item["task"], item["method"]) == (
                    seed,
                    mode,
                    task,
                    method,
                )
                net = make_net(seed, mode, search["found"] if mode == "found" else None).eval()
                if mode != "learn":
                    assert t.equal(net.routes(), item["state"]["given"])
                net.load_state_dict(item["state"])
                route = net.routes()
                rec = dict(
                    seed=seed,
                    mode=mode,
                    task=task,
                    method=method,
                    direction=di,
                    path_in=int(route[0].argmax()),
                    path_back=int(route[1].argmax()),
                    path_out=int(route[2].argmax()),
                )
                history = dict(item["curve"])
                rec.update({f"step{i}": history.get(i, "") for i in (1, 8, 32, 128, 256, 480)})
                tables["extra-fit"].append(rec)
                tables["extra-truth"].extend(
                    dict(v, method=method) for v in truth(net, inputs, seed, mode, task)
                )
                tables["extra-whole"].extend(
                    dict(v, method=method) for v in whole(net, seed, mode, task)
                )
        print("checked", seed, flush=True)
    tables["swap"].extend(swap_bank(primary, SEEDS))
    tables["swap"].extend(swap_bank(models, ALL[16:]))
    save(folder, tables)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    opts = ap.parse_args()
    evaluate(opts.models, opts.primary, opts.out)
