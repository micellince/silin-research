"""Held-out numeric tests, local cuts and checks of the paths actually taken."""

import csv
import io
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from cubes import (
    MODES,
    NEAR,
    OFFSETS,
    SEEDS,
    TASKS,
    N,
    build,
    direction,
    frames,
    source,
    t,
    target,
    trits,
)

HERE = Path(__file__).resolve().parent
SITES = tuple(x * 81 + y * 9 + z for x, y, z in product((0, 4, 8), repeat=3))
TRIALS = tuple(product((-1, 0, 1), (-1, 0, 1), (1, -1)))


def symbols(y):
    return "".join("NZP"[int(x) + 1] for x in y)


def save(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in files.items():
        stream = io.StringIO(newline="")
        wr = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(table)
        data = stream.getvalue().encode()
        path = folder / (name + ".csv")
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError("Different existing output. Choose a new folder.")
        else:
            path.write_bytes(data)


def truth_inputs(seed):
    src = source(direction(seed))
    fields = frames(200000 + seed, len(SITES))
    a, b, q = [f[:, None].repeat(1, 18, 1).reshape(-1, N) for f in fields]
    sites = t.tensor(SITES).repeat_interleave(18)
    ia = t.arange(len(sites))
    abq = t.tensor(TRIALS, dtype=t.float32).repeat(len(SITES), 1)
    a[ia, src[sites]], b[ia, src[sites]], q[ia, sites] = abq.unbind(1)
    return a, b, q


def patch(net, a, b, q, back, site):
    # A read-only single-position shortcut. It evaluates exactly the 27 parents.
    ix = t.tensor([site])
    code, hot = net.compress(a, b, back, NEAR[ix])
    assert hot.shape == (18, 1, 27, 3) and t.all(hot.sum(-1) == 1)
    raw = net.read(hot, q, ix)
    return trits(raw)[:, 0], code[:, 0], hot


@t.no_grad()
def truth(net, inputs, seed, mode, task):
    d = direction(seed)
    result = []
    for j, site in enumerate(SITES):
        a, b, q = (v[18 * j : 18 * j + 18] for v in inputs)
        back = q if task == "return" else t.zeros_like(q)
        predicted, codes, hot = patch(net, a, b, q, back, site)
        # Only the intermediate trit at i+d can carry the two changed source cells.
        mid = OFFSETS.index(d)
        key = codes[:, mid]
        if task != "return":
            assert t.equal(key[::2], key[1::2])
            assert (codes[:, t.arange(27) != mid] == codes[0, t.arange(27) != mid]).all()
        else:
            for i in (0, 1):
                mask = t.arange(27) != mid
                assert (codes[i::2, mask] == codes[i, mask]).all()
        opposite = patch(net, a, b, q, -back, site)[0] if task == "return" else predicted
        cut = t.zeros_like(hot)
        cut[..., 1] = 1
        silent = trits(net.read(cut, q, t.tensor([site])))[:, 0]
        only = cut.clone()
        only[:, :, mid] = hot[:, :, mid]
        alone = trits(net.read(only, q, t.tensor([site])))[:, 0]
        # Compare one complete 18-row background to full-volume inference.
        if j == (seed - 4501) % 27:
            full, z = net(a, b, q, back)
            assert t.equal(predicted, trits(full)[:, site])
            assert t.equal(codes, z[:, NEAR[site]])
        result.append(
            dict(
                seed=seed,
                mode=mode,
                task=task,
                site=site,
                bridge=symbols(key),
                prediction=symbols(predicted),
                cut=symbols(silent),
                opposite=symbols(opposite),
                only=symbols(alone),
            )
        )
    return result


@t.no_grad()
def whole(net, seed, mode, task):
    a, b, q = frames(300000 + seed, 16)
    src = source(direction(seed))
    zero = t.zeros_like(q)
    back = q if task == "return" else zero
    raw, z = net(a, b, q, back)
    Y = trits(raw)
    again = net(a, b, q, back)
    assert t.equal(raw, again[0]) and t.equal(z, again[1])
    assert z.shape == Y.shape == (16, N)
    expected = target(a, b, q, src, task)
    # A common translation of both inputs and query must commute with the networks.
    x = NEAR[:, OFFSETS.index((1, -1, 0))]
    rotated, other = net(a[:, x], b[:, x], q[:, x], back[:, x])
    assert t.equal(z[:, x], other) and t.equal(Y[:, x], trits(rotated))
    # Freeze the early code while preserving the true late cue on the outer grid.
    initial = net(a, b, q, zero)
    p0 = trits(initial[0])
    if task != "return":
        assert t.equal(z, initial[1]) and t.equal(Y, p0)
    swapped = trits(net(a, b, -q, -back)[0])
    initial_accuracy = (p0 == expected).sum(1)
    return [
        dict(
            seed=seed,
            mode=mode,
            task=task,
            frame=j,
            correct=int((Y[j] == expected[j]).sum()),
            early=int(initial_accuracy[j]),
            changed=int((Y[j] != swapped[j]).sum()),
            z_changed=int((z[j] != initial[1][j]).sum()),
            d0=int((z[j] == -1).sum()),
            d1=int((z[j] == 0).sum()),
            d2=int((z[j] == 1).sum()),
        )
        for j in range(16)
    ]


@t.no_grad()
def evaluate(models, output):
    tables = {k: [] for k in ("truth", "whole", "fit")}
    for seed in SEEDS:
        inputs = truth_inputs(seed)
        di = OFFSETS.index(direction(seed))
        for mode in MODES:
            for task in TASKS:
                item = t.load(
                    models / f"{seed}-{mode}-{task}.pt", map_location="cpu", weights_only=True
                )
                assert (item["seed"], item["mode"], item["task"]) == (seed, mode, task)
                net = build(seed, mode).eval()
                net.load_state_dict(item["state"])
                route = net.routes()
                assert route.shape == (3, 27)
                rec = dict(
                    seed=seed,
                    mode=mode,
                    task=task,
                    direction=di,
                    path_in=int(route[0].argmax()),
                    path_back=int(route[1].argmax()),
                    path_out=int(route[2].argmax()),
                )
                rec.update({f"step{i}": v for i, v in item["curve"]})
                tables["fit"].append(rec)
                tables["truth"].extend(truth(net, inputs, seed, mode, task))
                tables["whole"].extend(whole(net, seed, mode, task))
        print("tested", seed, flush=True)
    save(output, tables)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    opts = ap.parse_args()
    evaluate(opts.models, opts.out)
