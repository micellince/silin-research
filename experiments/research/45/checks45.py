"""Optional stronger checks. Requires the temporary training outputs and PyTorch."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from cubes import NEAR, SEEDS, TASKS, F, build, frames, t, trits
from recheck45 import ALL, METHODS, fit, marginal


@t.no_grad()
def check_channels():
    a, b, q = frames(940123, 2)
    for mode, count in (("given", 366), ("learn", 447)):
        net = build(SEEDS[0], mode)
        assert sum(p.numel() for p in net.parameters()) == count
        wi, wr, wo = net.routes()
        for back in (t.zeros_like(q), q):
            code, hot = net.compress(a, b, back)
            assert set(code.flatten().tolist()) <= {-1, 0, 1}
            assert t.equal(F.one_hot(code + 1, 3).float(), hot)
            # Compare vectorized marginalization to a literal sum over site and symbol.
            prob = marginal(net, a, b, q, back)
            for i in (0, 123, 728):
                for row in (0, 1):
                    exact = t.zeros(3)
                    for j, idx in enumerate(NEAR[i]):
                        x = t.stack([f[row, NEAR[idx]] @ w for f, w in ((a, wi), (b, wi), (back, wr))])
                        p = net.inner(x).softmax(-1)
                        for z in range(3):
                            y = t.cat((t.eye(3)[z], q[row, i : i + 1]))
                            exact += wo[j] * p[z] * net.outer(y).softmax(-1)
                    t.testing.assert_close(prob[row, i], exact, atol=1e-6, rtol=1e-5)
            # Straight-through training cannot change the forward state.
            with t.enable_grad():
                continuous, encoded = net.compress(a, b, back)
                assert t.equal(code, continuous) and t.equal(hot, encoded)
                assert t.equal(trits(net.read(hot, q)), trits(net.read(encoded, q)))
    print("Channel and parameter checks passed.", flush=True)


def matched_budget(folder, shard, parts):
    assert 0 <= shard < parts <= len(ALL)
    n = 0
    for seed in ALL[shard::parts]:
        for task, method in product(TASKS, METHODS):
            path = folder / f"{seed}-found-{task}-{method}.pt"
            recorded = t.load(path, map_location="cpu", weights_only=True)
            reference = fit(seed, "given", task, method, None, skip_given=8)
            assert reference["curve"] == recorded["curve"]
            for key, v in reference["state"].items():
                assert t.equal(v, recorded["state"][key]), (seed, task, method, key)
            n += 1
        print("matched", seed, flush=True)
    print("Identical curves and final parameters:", n, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = ArgumentParser()
    ap.add_argument("--models", type=Path)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    opts = ap.parse_args()
    check_channels()
    if opts.models:
        matched_budget(opts.models, opts.shard, opts.parts)
