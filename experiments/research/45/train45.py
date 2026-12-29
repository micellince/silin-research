"""Train all conditions from scratch. Optional shard for running on separate CPU cores."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from cubes import MODES, SEEDS, TASKS, t, train


def fit(folder, shard, parts):
    assert 0 <= shard < parts <= len(SEEDS)
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    for seed in SEEDS[shard::parts]:
        for mode in MODES:
            for task in TASKS:
                path = folder / f"{seed}-{mode}-{task}.pt"
                if path.exists():
                    raise FileExistsError(path)
                net, curve = train(seed, mode, task)
                t.save(
                    dict(seed=seed, mode=mode, task=task, curve=curve, state=net.state_dict()), path
                )
        print("seed", seed, "total elapsed seconds", round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    fit(args.models, args.shard, args.parts)
