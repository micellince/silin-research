"""Post-result factorial: train a ternary bottleneck, with and without discrete route search."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from time import perf_counter

from cubes import (
    EVAL,
    MODES,
    NEAR,
    OFFSETS,
    SEEDS,
    STEPS,
    TASKS,
    F,
    N,
    Pair,
    build,
    direction,
    frames,
    rng,
    source,
    t,
    target,
    trits,
)

ALL = SEEDS + tuple(range(4517, 4533))
ROUTES = MODES + ("found",)
METHODS = ("straight", "marginal")
SPAN = tuple(product(range(-2, 3), repeat=3))
IDX = t.arange(N).reshape(9, 9, 9)
TABLE = t.stack([t.roll(IDX, tuple(-v for v in step), (0, 1, 2)).flatten() for step in SPAN])
UNITS = t.eye(3).repeat(2, 1)
CUES = t.tensor([[-1.0]] * 3 + [[1.0]] * 3)


def steps(delta):
    first = tuple((v > 0) - (v < 0) for v in delta)
    second = tuple(v - w for v, w in zip(delta, first))
    return tuple(map(OFFSETS.index, (second, tuple(-x for x in first), first)))


def layout(net, delta):
    i = t.tensor(steps(delta))
    net.given.copy_(F.one_hot(i, 27))
    assert t.equal(NEAR[NEAR[:, i[2]], i[0]], TABLE[SPAN.index(delta)])


def addresses(a, b, q, ix):
    return ((a[:, ix] + 1) * 6 + (b[:, ix] + 1) * 2 + ((q + 1) / 2)).long()


def locate(a, b, q, observed):
    """No direction, seed or task identifier here. All 125 candidate offsets are searched."""
    assert a.shape == b.shape == q.shape == observed.shape == (8, N)
    counts = []
    for ix in TABLE:
        codes = addresses(a, b, q, ix) * 3 + (observed + 1)
        counts.append(t.bincount(codes.flatten(), minlength=54).reshape(18, 3))
    best, lookup = t.stack(counts).max(-1)
    scores = best.sum(-1)
    k = int(scores.argmax())
    return k, int(scores[k]), int((scores == scores[k]).sum()), lookup[k] - 1


def prepare(seed, task):
    src = source(direction(seed))
    a, b, q = frames(100000 + seed, STEPS)
    first = (a[:8], b[:8], q[:8])
    y = target(*first, src, task)
    # Separate numeric inputs only for diagnostics, never returned to the optimizer.
    test = frames(400000 + seed, 8)
    key = target(*test, src, task)
    g = rng(seed + 500000)

    def disorder(field):
        return t.stack([row[t.randperm(N, generator=g)] for row in field])

    def measure(labels, new):
        k, score, ties, table = locate(*first, labels)
        h = addresses(*test, TABLE[k])
        hits = int((table[h] == new).sum())
        return k, score, ties, hits

    k, score, ties, hits = measure(y, key)
    j, shuffled, sties, null = measure(disorder(y), disorder(key))
    assert t.equal(TABLE[k], src) == (SPAN[k] == tuple(2 * x for x in direction(seed)))
    return dict(
        seed=seed,
        task=task,
        found=k,
        true=SPAN.index(tuple(2 * x for x in direction(seed))),
        train=score,
        ties=ties,
        held=hits,
        null_route=j,
        null_train=shuffled,
        null_ties=sties,
        null_held=null,
    )


def marginal(net, a, b, q, back):
    wi, wr, wo = net.routes()
    v = t.stack((a[:, NEAR] @ wi, b[:, NEAR] @ wi, back[:, NEAR] @ wr), -1)
    p = net.inner(v).softmax(-1)
    # Sum over the candidate site and its three possible messages for training only.
    mass = (p[:, NEAR, :] * wo[:, None]).sum(-2)
    cond = net.outer(t.cat((UNITS, CUES), 1)).softmax(-1).reshape(2, 3, 3)
    conditional = cond[(q > 0).long()]
    return (mass.unsqueeze(-1) * conditional).sum(-2)


def make_net(seed, mode, route):
    if mode == "found":
        # A placeholder coordinate is overwritten before use. Only the chosen offset survives.
        net = Pair(seed, "given", (0, 0, 0))
        layout(net, SPAN[route])
        return net
    return build(seed, mode)


def fit(seed, mode, task, method, route, skip_given=0):
    assert skip_given == 0 or (skip_given == 8 and mode == "given")
    net = make_net(seed, mode, route)
    src = source(direction(seed))
    opt = t.optim.Adam(net.parameters(), lr=0.032, foreach=False)
    a, b, q = frames(100000 + seed, STEPS)
    curve = []
    for i in range(8 if mode == "found" else skip_given, STEPS):
        x, y, s = a[i : i + 1], b[i : i + 1], q[i : i + 1]
        back = s if task == "return" else t.zeros_like(s)
        trace = i + 1 in EVAL
        if method == "straight":
            raw = net(x, y, s, back)[0]
            loss_in = raw
        else:
            mass = marginal(net, x, y, s, back)
            loss_in = mass.clamp_min(1e-30).log()
            if trace:
                with t.no_grad():
                    raw = net(x, y, s, back)[0]
                assert t.allclose(mass.sum(-1), t.ones_like(s), atol=1e-6)
        wanted = target(x, y, s, src, task)
        label = wanted.flatten() + 1
        loss = (F.cross_entropy if method == "straight" else F.nll_loss)(loss_in.reshape(-1, 3), label)
        if trace:
            curve.append((i + 1, int((trits(raw) == wanted).sum())))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert all(t.isfinite(x).all() for x in net.parameters())
    return dict(seed=seed, mode=mode, task=task, method=method, curve=curve, state=net.state_dict())


def train_all(folder, shard, parts):
    assert 0 <= shard < parts <= len(ALL)
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    for seed in ALL[shard::parts]:
        for task in TASKS:
            route = prepare(seed, task)["found"]
            for mode, method in product(ROUTES, METHODS):
                if seed in SEEDS and mode in MODES and method == "straight":
                    continue
                path = folder / f"{seed}-{mode}-{task}-{method}.pt"
                if path.exists():
                    raise FileExistsError(path)
                t.save(fit(seed, mode, task, method, route if mode == "found" else None), path)
        print(seed, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    opts = ap.parse_args()
    train_all(opts.models, opts.shard, opts.parts)
