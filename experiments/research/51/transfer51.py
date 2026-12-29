"""Switching a learning rule with and without carrying over the current belief."""

from argparse import ArgumentParser
from pathlib import Path

from clock51 import RATES, Bank, histories, np, rows, write

SEEDS = tuple(range(5229, 5293))


class Reweight(Bank):
    def observe(self, y):
        super().observe(y)
        self.model = 0.9995 * self.model + 0.0005 / 4


class Share(Bank):
    sparse = False

    def observe(self, y):
        x, r = self.open
        super().observe(y)
        rate = (0.005 * (x != r) if self.sparse else np.full(len(x), 0.0005))[None, :, None, None]
        joint = self.model[:, :, None, None] * self.mass
        joint = (1 - rate) * joint + rate * joint.mean(0, keepdims=True)
        self.model = joint.sum((2, 3))
        self.mass = joint / self.model[:, :, None, None]


class Sparse(Share):
    sparse = True


VERSIONS = dict(held=Bank, weight=Reweight, carry=Share, sparse=Sparse)


def one(q, name):
    counts = histories(SEEDS, q, bank=VERSIONS[name])
    for row in rows(SEEDS, q, counts):
        if row["arm"] == "mix":
            row["arm"] = name
            yield row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    assert 0 <= args.shard < args.parts
    jobs = [(q, v) for q in RATES for v in VERSIONS]
    for q, v in jobs[args.shard :: args.parts]:
        write(args.out / "transfer" / f"{q}-{v}.csv", one(q, v))
        print(q, v, "finished", flush=True)
