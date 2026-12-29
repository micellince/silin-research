"""Compare pre-decision evidence against a shared learned bias."""

from argparse import ArgumentParser
from pathlib import Path

from connect48 import LR, WORLDS, Gate, challenges, np
from run48 import simulate, write

SEEDS = tuple(range(4849, 4897))
NAMES = ("long", "prior", "sharp", "gate", "slope", "split")


class Split(Gate):
    def __init__(self, seeds):
        super().__init__(seeds)
        self.slope = np.ones(self.n)
        self.offset = np.zeros((self.n, 2))

    def forecast(self, f):
        p, g = super().forecast(f)
        odds = np.log(np.maximum(1e-12, f.base) / np.maximum(1e-12, 1 - f.base))
        self.regime = (f.base[5] >= 0.5).astype(int)
        self.input4 = odds[4].copy()
        change = np.stack(
            (odds[2], (self.slope - 1) * odds[4], self.offset[self.seed_index, self.regime])
        )
        for shift, i in zip(change, (2, 4, 5)):
            g[i] = 1 / (1 + np.exp(-odds[i] - shift))
            g[i, f.base[i] == 0] = 0
            p[i] = f.long[i] + g[i, :, None, None] * (f.short[i] - f.long[i])
            p[i, shift == 0] = f.prior[i, shift == 0]
        return p, g

    def update(self, key, y):
        if self.pending is None:
            raise RuntimeError("No pending step")
        f, x, h, g, p = self.pending
        ix = (self.arm_index, self.seed_index, key, y)
        signal = g - g * f.short[ix] / p[ix]
        self.slope = np.clip(self.slope - 0.02 * signal[4] * self.input4, 0.25, 4.0)
        self.offset[self.seed_index, self.regime] -= LR * signal[5]
        dz = signal[3, :, None] * self.v[3] * (1 - h[3] ** 2)
        self.w[3] -= LR * dz[..., None] * x[3, :, None, :]
        self.v[3] -= LR * signal[3, :, None] * h[3]
        self.b[3] -= LR * signal[3]
        actual = np.stack((f.long[ix], f.short[ix]), -1)
        self.trace += (actual[..., None] - self.trace) * np.array([1 / 8, 1 / 128])
        self.pending = None
        self.updates += 1

    def verify(self):
        super().verify()
        assert np.isfinite(self.offset).all() and np.isfinite(self.slope).all()
        assert ((self.slope >= 0.25) & (self.slope <= 4)).all()
        assert not self.b[[0, 1, 2, 4, 5]].any()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--world", choices=WORLDS)
    args = parser.parse_args()
    for world in WORLDS if args.world is None else (args.world,):
        scene = challenges(SEEDS, world)
        results = simulate(SEEDS, scene, factory=Split)
        for k, v in results.items():
            write(
                args.out / "split" / (world + "-" + k + ".csv"), v.rows(SEEDS, world, k, scene, NAMES)
            )
        print(world, "done", flush=True)
