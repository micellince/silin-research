"""A single post-observation update with a frozen communication partner."""

from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path

from cubes import NEAR, SEEDS, F, N, build, direction, frames, rng, source, t, target
from exchange45 import pair_codes, read_protocol
from loop45 import TURNS, closed
from recheck45 import ALL, METHODS, fit, marginal
from score45 import HERE, save, symbols

MORE = tuple(range(4533, 4549))
ARMS = ("frozen", "continue", "outer", "inner", "shuffled")


def restore(seed, mode, method, primary, models):
    if seed in MORE:
        assert mode == "given"
        item = fit(seed, "given", "sum", method, None)
    else:
        if mode == "given" and seed in SEEDS and method == "straight":
            f = primary / f"{seed}-given-sum.pt"
        else:
            f = models / f"{seed}-{mode}-sum-{method}.pt"
        item = t.load(f, weights_only=True, map_location="cpu")
    assert (item["seed"], item["mode"], item.get("method", "straight"), item["task"]) == (
        seed,
        mode,
        method,
        "sum",
    )
    net = build(seed, "given")
    assert t.equal(net.given, item["state"]["given"])
    net.load_state_dict(item["state"])
    return net.eval()


def continue_training(net, rows, method):
    opt = t.optim.Adam(net.parameters(), lr=0.032, foreach=False)
    net.train()
    for a, b, q, observed in zip(*(v.split(1) for v in rows)):
        if method == "straight":
            logits, _ = net(a, b, q, t.zeros_like(q))
            loss = F.cross_entropy(logits.reshape(-1, 3), observed.flatten() + 1)
        else:
            p = marginal(net, a, b, q, t.zeros_like(q))
            loss = F.nll_loss(p.reshape(-1, 3).clamp_min(1e-30).log(), observed.flatten() + 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()


@t.no_grad()
def update(mlp, rows, labels):
    # Equal weight per distinct input. Labels are outcomes or the rewards for three trial messages.
    inputs, idx = t.unique(rows, dim=0, sorted=True, return_inverse=True)
    counts = t.bincount(idx)
    y = t.zeros(len(inputs), 3, dtype=t.double)
    y.index_add_(0, idx, labels.double())
    y /= counts[:, None]
    design = t.cat((mlp[:2](inputs), t.ones(len(inputs), 1)), 1).double()
    fit = t.linalg.lstsq(design, y, driver="gelsd", rcond=1e-10)
    assert t.isfinite(fit.solution).all()
    mlp[-1].weight.copy_(fit.solution[:-1].T)
    mlp[-1].bias.copy_(fit.solution[-1])
    return int(fit.rank), len(inputs)


@t.no_grad()
def learn_local(net, rows, outside):
    a, b, q, observed = rows
    middle = NEAR[:, net.given[2].argmax()]
    src = NEAR[middle, net.given[0].argmax()]
    if outside:
        _, hot = net.compress(a, b, t.zeros_like(q))
        x = t.cat((hot[:, middle], q.unsqueeze(-1)), 2).reshape(-1, 4)
        y = F.one_hot(observed.flatten() + 1, 3)
        return update(net.outer, x, y)
    # Ask the frozen receiver what each trial would produce with the actual switch.
    candidates = (read_protocol(net.outer) - 1).T[(q < 0).long()]
    reward = (candidates == observed.unsqueeze(-1)).reshape(-1, 3)
    x = t.stack((a[:, src], b[:, src], t.zeros_like(q)), 2).reshape(-1, 3)
    return update(net.inner, x, reward)


def new_series(seed):
    src = source(direction(seed))
    a, b, q = frames(1100000 + seed, TURNS)
    series = [a[:1], b[:1]]
    for i in range(TURNS):
        series.append(target(series[-2], series[-1], q[i : i + 1], src, "sum").float())
    assert all(t.equal(series[i], series[TURNS + i]) for i in (0, 1))
    return series, q


@t.no_grad()
def assess(net, series, seed, mode, method):
    inner = pair_codes(net)
    outer = read_protocol(net.outer)
    correct = t.tensor([(i + j + 1) % 3 - 1 for i, j in product((-1, 0, 1), repeat=2)])
    vals = outer[inner] - 1
    hits = int((vals == correct[:, None]).sum())
    trace = list(closed(net, series, seed, mode, method))
    return dict(
        inside=symbols(inner - 1),
        outside=symbols(outer.flatten() - 1),
        hits=hits,
        free=sum(v["free"] for v in trace),
        fresh=sum(v["fresh"] for v in trace),
        first=next((v["step"] for v in trace if v["free"] != N), 0),
        pair=int(trace[-1]["free"] == trace[-1]["previous"] == N),
    )


def run(primary, models, out):
    results = []
    for seed in MORE + ALL:
        x = frames(900000 + seed, 8)
        z = target(*x, source(direction(seed)), "sum")
        g = rng(1000000 + seed)
        shuffled = t.stack([v[t.randperm(N, generator=g)] for v in z])
        series = new_series(seed)
        for mode, method in product((("given",) if seed in MORE else ("given", "found")), METHODS):
            before = restore(seed, mode, method, primary, models)
            for arm in ARMS:
                net = deepcopy(before)
                rank, n = 0, 0
                if arm == "continue":
                    continue_training(net, (*x, z), method)
                if arm in ("outer", "inner", "shuffled"):
                    rank, n = learn_local(
                        net, (*x, shuffled if arm == "shuffled" else z), arm == "outer"
                    )
                    layer = "outer" if arm == "outer" else "inner"
                    for k, v in before.state_dict().items():
                        if not k.startswith(layer + ".2."):
                            assert t.equal(net.state_dict()[k], v)
                results.append(
                    dict(
                        seed=seed,
                        mode=mode,
                        method=method,
                        arm=arm,
                        rank=rank,
                        n=n,
                        **assess(net, series, seed, mode, method),
                    )
                )
        print("repair", seed, flush=True)
    save(out, {"repair": results})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = ArgumentParser()
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    opts = ap.parse_args()
    run(opts.primary, opts.models, opts.out)
