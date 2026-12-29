"""Infer the chance of an event-wide reversal. Also test the limit imposed by identical observations."""

from argparse import ArgumentParser
from pathlib import Path

from evidence50 import (
    CELLS,
    COUNTS,
    RATE,
    STEP,
    Credence,
    Pair,
    cases,
    choose,
    neighbors,
    np,
    response,
    rng,
)
from run50 import DRIVER, simulate, write

ARMS = ("pooled", "sources", "drift", "limit", "shared")
SEEDS = tuple(range(5033, 5065))
KINDS = ("independent", "coherent", "intermittent")
RATES = np.array([0.0, 0.002, 0.01, 0.04, 0.12, 0.28])
LENGTHS = (1, 2, 4, 8)


class Calibrated(Credence):
    def __init__(self):
        super().__init__()
        self.mass = np.full((2, len(COUNTS), len(RATES), 2), 1 / (2 * len(RATES)))

    def predict(self):
        chosen = super().predict()
        adopted = self.mass.sum(2)
        chosen[[0, 2]] = adopted[..., 1] > adopted[..., 0]
        self.pending = chosen.copy()
        return chosen

    def update(self, evidence):
        super().update(evidence)
        ratio = RATE * np.cumsum(evidence, dtype=np.int64)[COUNTS - 1]
        generated = np.exp(np.minimum(0, np.stack([-ratio, ratio], -1)))
        v = RATES[None, :, None]
        likelihood = (1 - v) * generated[:, None, :] + v * generated[:, None, ::-1]
        joint = self.mass * likelihood[None, :, :, :]
        posterior = joint / joint.sum((2, 3), keepdims=True)
        self.mass = (1 - STEP) * posterior + STEP * posterior[:, :, :, ::-1]
        self.mass[1] = 0.998 * self.mass[1] + 0.002 * self.mass[1].mean(1, keepdims=True)


def summarize(seed, kind, log):
    widths, records, pulse, after, _ = log
    blocks = np.repeat(np.arange(24), widths)
    step = np.concatenate([np.arange(n) for n in widths])
    for tier in range(3):
        for name, region in [("2-4", (step >= 1) & (step < 4)), ("rest", step >= 16)]:
            use = region & (blocks // 8 == tier) & (blocks != 0)
            values = {k: v[use].sum(0) for k, v in records.items()}
            for a, label in enumerate(ARMS):
                for j, m in enumerate(COUNTS):
                    yield dict(
                        seed=seed,
                        kind=kind,
                        tier=tier + 1,
                        part=name,
                        arm=label,
                        sources=m,
                        steps=use.sum(),
                        pulses=pulse[use].sum(),
                        after=after[use].sum(),
                        mistakes=values["mistakes"][a, j],
                        actual=values["actual"][a, j],
                        bad_after=values["bad_after"][a, j],
                    )


def fork(seed, net, length, permanent):
    w, p = cases(seed)
    observer = Calibrated()
    g = rng(seed, 149)
    current = g.integers(3, size=CELLS)
    events = []
    for t in range(96 + length + 6):
        selection = observer.predict()
        x = neighbors(current)
        guess = net.forecast(x)
        goal = g.integers(3)
        at = g.integers(CELLS)
        proposed = choose(guess[selection[DRIVER], :, at], goal, g.permutation(3))
        r = (proposed + g.choice([0, 1, 2], p=[0.75, 0.125, 0.125])) % 3
        regime = int(t >= 96 and (permanent or t < 96 + length))
        original = response(x, r, p[regime], w[regime])[1]
        arrived = np.where(g.random(CELLS) < 0.15, g.integers(3, size=CELLS), original)
        events.append((current, r, selection, arrived))
        votes = (guess[:, r] == arrived).astype(np.int8)
        observer.update((votes[1] - votes[0])[g.permutation(CELLS)])
        current = arrived
    np.testing.assert_allclose(observer.mass.sum((2, 3)), 1.0, atol=1e-12)
    return events


def counterfactual(seed, net):
    for length in LENGTHS:
        cut = 96 + length
        short = fork(seed, net, length, False)
        long = fork(seed, net, length, True)
        assert all(np.array_equal(a, b) for t in range(cut) for a, b in zip(short[t], long[t]))
        assert all(np.array_equal(a, b) for a, b in zip(short[cut][:3], long[cut][:3]))
        assert not np.array_equal(short[cut][-1], long[cut][-1])
        for wait in (0, 1, 2, 5):
            for a, label in enumerate(ARMS):
                for j, m in enumerate(COUNTS):
                    yield dict(
                        seed=seed,
                        length=length,
                        wait=wait,
                        arm=label,
                        sources=m,
                        short_correct=int(short[cut + wait][2][a, j] == 0),
                        long_correct=int(long[cut + wait][2][a, j] == 1),
                    )


def run(seed, out):
    model = Pair(seed)
    model.train(seed)
    write(out / "fork" / (str(seed) + ".csv"), counterfactual(seed, model))

    def rows():
        for kind in KINDS:
            yield from summarize(seed, kind, simulate(seed, model, kind, factory=Calibrated))

    write(out / "uncertain" / (str(seed) + ".csv"), rows())
    print(seed, "ok", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    args = ap.parse_args()
    assert 0 <= args.shard < args.parts
    for seed in SEEDS[args.shard :: args.parts]:
        run(seed, args.out)
