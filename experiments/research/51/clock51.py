"""Separate elapsed turns from opportunities to tell explanations apart."""

from argparse import ArgumentParser
from pathlib import Path

from run51 import PERM, np, sample, write

SEEDS = tuple(range(5165, 5229))
STEPS = 16384
ARMS = ("fixed", "turn", "rare", "diverge", "mix")
CASES = ("still", "elapsed", "opportunity", "middle")
RATES = (2, 20, 250)
CUTS = (0, 1024, 4096, 4160, 8192, 12288, 12352, 16384)
KEYS = (
    "n",
    "changed",
    "hit",
    "alternate",
    "certain",
    "wrong",
    "unsure",
    "error",
    "nll",
    "turn",
    "mix_fixed",
    "mix_turn",
    "mix_rare",
    "mix_diverge",
)
INPUT = np.eye(3)[PERM].reshape(6, 9)


class Bank:
    def __init__(self, n):
        self.mass = np.full((4, n, 2, 6), 1 / 12)
        self.model = np.full((4, n), 1 / 4)
        self.open = None

    def forecast(self, x):
        if self.open is not None:
            raise RuntimeError("observation missing")
        n = len(x)
        self.open = (x.copy(),)
        pooled = self.model[:, :, None, None]
        allw = np.concatenate((self.mass, (self.mass * pooled).sum(0, keepdims=True)))
        tab = (allw @ INPUT).reshape(5, n, 2, 3, 3)
        # Column 0 predicts by cue, column 1 by response.
        probs = 0.05 + 0.85 * (tab[:, :, 1] + tab[:, np.arange(n), 0, x][:, :, None, :])
        return probs, allw[:, :, 1].sum(-1), self.model.copy()

    def commit(self, action):
        if self.open is None or len(self.open) != 1:
            raise RuntimeError("action out of order")
        self.open = (self.open[0], action.copy())

    def observe(self, y):
        if self.open is None or len(self.open) != 2:
            raise RuntimeError("no response")
        x, r = self.open
        results = PERM.T[np.stack((x, r), axis=1)]
        self.mass *= np.where(results == y[:, None, None], 0.90, 0.05)[None]
        evidence = self.mass.sum((2, 3))
        self.model *= evidence
        np.maximum(self.model, 1e-200, out=self.model)
        self.model /= self.model.sum(0)
        self.mass /= evidence[:, :, None, None]
        np.maximum(self.mass, 1e-200, out=self.mass)
        a = np.stack((np.zeros(len(x)), np.full(len(x), 0.005), 0.005 * (x != r), 0.05 * (x != r)))
        self.mass += a[:, :, None, None] * (self.mass[:, :, ::-1] - self.mass)
        self.open = None


def histories(seeds, rate, steps=STEPS, probe=None, bank=Bank):
    n = len(seeds)
    nn = n * len(CASES)
    base = np.repeat(np.arange(n), len(CASES))
    case = np.arange(nn) % len(CASES)
    idx = np.arange(nn)
    table, h, raw, odds, move, noise, rnd = (
        np.stack(v) for v in zip(*(sample(s, steps) for s in seeds))
    )
    table = table[base]
    p = np.stack([np.random.default_rng([s, 19]).random(steps) for s in seeds])
    first = np.array([np.random.default_rng([s, 20]).integers(2) for s in seeds])
    source = first[base]
    model = bank(nn)
    counts = np.zeros((len(CUTS) - 1, 2, len(ARMS), nn, len(KEYS)), np.int64)
    for t in range(steps):
        x = raw[base, t]
        prob, mass, weight = model.forecast(x)
        diff = odds[base, t] < rate
        r = (x + move[base, t] * diff) % 3
        model.commit(r)
        truth = table[idx[:, None], np.where(source[:, None], np.arange(3), x[:, None])]
        y = np.where(noise[base, t], rnd[base, t], truth[idx, r])
        if probe:
            probe(t, model, x, r, prob, mass, weight, source, y)
        hit = prob.argmax(-1)
        equals = hit == truth
        # At a switch probability of .05 the mathematical boundary .95 is a tie.
        more = mass > 0.95 + 1e-12
        less = mass < 0.05 - 1e-12
        correct = more * (source == 1) | less * (source == 0)
        wrong = more * (source == 0) | less * (source == 1)
        block = np.searchsorted(CUTS, t, side="right") - 1
        obs = prob[:, idx, r, y]
        parts = [
            np.ones_like(correct),
            np.broadcast_to(diff, correct.shape),
            hit[:, idx, r] == y,
            equals.sum(-1) - equals[:, idx, r],
            correct,
            wrong,
            ~(correct | wrong),
            np.rint(1e6 * (mass - source) ** 2),
            np.rint(-1e6 * np.log(obs)),
            np.broadcast_to(source, correct.shape),
        ]
        extra = np.zeros((len(ARMS), nn, 4))
        extra[-1] = np.rint(1e6 * weight.T)
        values = np.concatenate((np.stack(parts, -1), extra), -1).astype(np.int64)
        counts[block, diff.astype(int), :, idx, :] += values.transpose(1, 0, 2)
        model.observe(y)
        # Regime is updated after this execution, unseen by the bank.
        uniform = p[base, t]
        flip = ((case == 1) | ((case == 3) & (4096 <= t < 12288))) & (uniform < 0.005)
        flip |= (case == 2) & diff & (uniform < 0.05)
        source = source ^ flip
    return counts


def rows(seeds, rate, counts):
    for i, seed in enumerate(seeds):
        for c, name in enumerate(CASES):
            for b, (lo, hi) in enumerate(zip(CUTS, CUTS[1:])):
                for diff in (0, 1):
                    for m, arm in enumerate(ARMS):
                        record = dict(
                            seed=seed,
                            world=name,
                            per1000=rate,
                            begin=lo + 1,
                            end=hi,
                            distinct=diff,
                            arm=arm,
                        )
                        record.update(zip(KEYS, counts[b, diff, m, len(CASES) * i + c]))
                        yield record


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    assert 0 <= args.shard < args.parts
    for rate in RATES[args.shard :: args.parts]:
        write(args.out / "clocks" / f"{rate}.csv", rows(SEEDS, rate, histories(SEEDS, rate)))
        print("clock", rate, "done", flush=True)
