"""Small finite-alphabet control, then closed-loop forecasts from unseen initial pairs."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from cubes import (
    MODES,
    SEEDS,
    STEPS,
    TASKS,
    F,
    direction,
    frames,
    rng,
    source,
    t,
    target,
    trits,
)
from recheck45 import ALL, METHODS, ROUTES, TABLE, locate, make_net
from score45 import HERE, save, symbols, truth, truth_inputs, whole

CANDIDATES = t.tensor(list(product(range(3), repeat=6))).reshape(729, 3, 2)
TURNS = 72


def solve(counts, seed):
    """Score both functions jointly. Counts are indexed by visible input, query and observed value."""
    rolls = rng(800000 + seed)
    tables = CANDIDATES[t.randperm(729, generator=rolls)]
    # For each outside table, input value and possible trit, count exact hits.
    scores = t.einsum("gqy,nhqy->ngh", counts.double(), F.one_hot(tables, 3).double())
    order = t.randperm(3, generator=rolls)
    best, index = scores[:, :, order].max(-1)
    totals = best.sum(1)
    k = int(totals.argmax())
    return order[index[k]], tables[k], int(totals[k]), int((totals == totals[k]).sum())


def load_readout(mlp, x, values):
    """Keep the random tanh features. Fit only the last linear map on its finite alphabet."""
    features = mlp[:2](x)
    design = t.cat((features, t.ones(len(x), 1)), 1).double()
    desired = F.one_hot(values, 3).double()
    fit = t.linalg.lstsq(design, desired, driver="gelsd", rcond=1e-10)
    mlp[-1].weight.copy_(fit.solution[:-1].T)
    mlp[-1].bias.copy_(fit.solution[-1])
    return int(fit.rank), mlp(x).argmax(-1)


def solve_frames(seed, train, observed, has_back):
    a, b, q = train
    route, _, _, _ = locate(a, b, q, observed)
    net = make_net(seed, "found", route).eval()
    ia, ib = a[:, TABLE[route]].long() + 1, b[:, TABLE[route]].long() + 1
    qi = (q > 0).long()
    group = ia * 3 + ib
    if has_back:
        group = group * 2 + qi
    size = 18 if has_back else 9
    cells = 6 * group + 3 * qi + observed + 1
    counts = t.bincount(cells.flatten(), minlength=6 * size).reshape(size, 2, 3)
    inside, outside, score, ties = solve(counts, seed)
    alphabet = (-1.0, 0.0, 1.0)
    x = t.tensor(list(product(alphabet, alphabet, (-1.0, 1.0) if has_back else (0.0,))))
    y = t.cat((t.eye(3).repeat_interleave(2, 0), t.tensor([[-1.0], [1.0]] * 3)), 1)
    r1, u = load_readout(net.inner, x, inside)
    r2, v = load_readout(net.outer, y, outside.flatten())
    z = trits(net(a, b, q, q if has_back else t.zeros_like(q))[0])
    record = dict(
        route=route,
        observations=" ".join(map(str, counts.flatten().tolist())),
        best=score,
        ties=ties,
        rank_inner=r1,
        rank_outer=r2,
        plan_in=symbols(inside - 1),
        plan_out=symbols(outside.flatten() - 1),
        actual_in=symbols(u - 1),
        actual_out=symbols(v - 1),
        fitted=int((z == observed).sum()),
    )
    return net, record


def trajectory(seed):
    src = source(direction(seed))
    a, b, q = frames(700000 + seed, TURNS)
    actual = [a[0:1], b[0:1]]
    for i in range(TURNS):
        actual.append(target(actual[-2], actual[-1], q[i : i + 1], src, "sum").float())
    assert all(t.equal(actual[i], actual[i + TURNS]) for i in range(2))
    return actual, q


def closed(net, trajectory, seed, mode, method):
    actual, q = trajectory
    a, b = actual[:2]
    zero = t.zeros_like(a)
    for i in range(TURNS):
        switch = q[i : i + 1]
        fresh = trits(net(actual[i], actual[i + 1], switch, zero)[0])
        queued = trits(net(a, b, switch, zero)[0]).float()
        if t.equal(a, actual[i]) and t.equal(b, actual[i + 1]):
            assert t.equal(fresh, queued)
        a, b = b, queued
        yield dict(
            seed=seed,
            mode=mode,
            method=method,
            step=i + 1,
            fresh=int((fresh == actual[i + 2]).sum()),
            free=int((b == actual[i + 2]).sum()),
            previous=int((a == actual[i + 1]).sum()),
        )


def sum_nets(seed, models, primary, route):
    for mode, method in product(ROUTES, METHODS):
        if seed in SEEDS and mode in MODES and method == "straight":
            file = primary / f"{seed}-{mode}-sum.pt"
        else:
            file = models / f"{seed}-{mode}-sum-{method}.pt"
        saved = t.load(file, map_location="cpu", weights_only=True)
        assert (saved["seed"], saved["mode"], saved["task"], saved.get("method", "straight")) == (
            seed,
            mode,
            "sum",
            method,
        )
        net = make_net(seed, mode, route if mode == "found" else None).eval()
        net.load_state_dict(saved["state"])
        yield net, mode, method


@t.no_grad()
def run(models, primary, out):
    tables = {k: [] for k in ("logic-fit", "logic-truth", "logic-whole", "loop")}
    for seed in ALL:
        inputs = truth_inputs(seed)
        train = tuple(f[:8] for f in frames(100000 + seed, STEPS))
        src = source(direction(seed))
        actual = trajectory(seed)
        for task in TASKS:
            observed = target(*train, src, task)
            net, record = solve_frames(seed, train, observed, task == "return")
            tables["logic-fit"].append(dict(seed=seed, task=task, **record))
            tables["logic-truth"].extend(truth(net, inputs, seed, "found", task))
            tables["logic-whole"].extend(whole(net, seed, "found", task))
            if task == "sum":
                tables["loop"].extend(closed(net, actual, seed, "found", "finite"))
                for saved, mode, method in sum_nets(seed, models, primary, record["route"]):
                    tables["loop"].extend(closed(saved, actual, seed, mode, method))
        print("loop", seed, flush=True)
    save(out, tables)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    opts = ap.parse_args()
    run(opts.models, opts.primary, opts.out)
