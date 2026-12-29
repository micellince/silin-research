"""Relevance may resume under a different rule. Online posterior over five persistence rates."""

from argparse import ArgumentParser
from pathlib import Path

from memory54 import MATRIX, PERMS, SIZE, Beliefs, Phys, World, np
from run54 import random, write

SEEDS = tuple(range(5433, 5465))
RATES = (0, 0.05, 0.25, 0.50, 1.0)
WORLDS = ("same", "reverse", "mixed", "drift")
ARMS = ("flat", "stay", "p05", "p25", "p50", "reset", "mix")
SECTIONS = ("idle", "tail", "first", "adapt", "recover", "late")
R = np.array(RATES)[None, :, None]
N = 24


class Routing:
    def __init__(self):
        self.base = Beliefs(4)
        self.a = np.full((4, 5, SIZE), 0.9 / SIZE)
        self.wait = np.full((4, 5, SIZE), 0.1 / SIZE)
        self.model = np.full((4, 5), 0.2)
        self.pending = False

    def predict(self, options):
        if self.pending:
            raise RuntimeError("outstanding observation")
        self.pending = True
        u = np.concatenate(
            (self.base.flat[:, None], self.a, (self.a * self.model[:, :, None]).sum(1, keepdims=True)),
            1,
        )
        tables = (u.reshape(4, 7, 12, 6) @ MATRIX).reshape(4, 7, 36, 3)
        p = options.reshape(3, 36) @ tables
        mass = u.sum(-1)[:, :, None, None]
        return 0.7 * p + 0.10 * mass + (1 - mass) / 3

    def update(self, sensors, receipt):
        if not self.pending:
            raise RuntimeError("no preceding forecast")
        self.pending = False
        self.base.observe(sensors, receipt)
        condition = np.where(PERMS[:, sensors].T.reshape(1, SIZE) == receipt[:, None], 0.80, 0.10)
        a = self.a * condition[:, None, :]
        w = self.wait / 3
        total = (a + w).sum(-1, keepdims=True)
        self.model *= total[:, :, 0]
        self.model = np.maximum(self.model, 1e-200)
        self.model /= self.model.sum(-1, keepdims=True)
        a /= total
        w /= total
        self.a = (
            0.990 * a
            + 0.005 * a.mean(-1, keepdims=True)
            + 0.005 * ((1 - R) * w + R * w.mean(-1, keepdims=True))
        )
        self.wait = 0.995 * w + 0.005 * a


def schedule(seed):
    # Re-use the first 1024 physical steps once across all branches.
    g = random(seed, 20)
    prior = np.full(4, g.integers(2))
    yield -1, -1, 1024, prior.copy(), None, None
    for k in range(N):
        idle = g.integers(48, 193)
        active = g.integers(80, 177)
        switch = g.random(4) < np.array([0.0, 1.0, 0.5, 0.90 if 8 <= k < 16 else 0.1])
        prior = prior ^ switch
        for j, n in enumerate((idle - 32, 32, 1, 15, 48, active - 64)):
            yield k, j, n, prior.copy() if j >= 2 else None, switch.copy(), idle + active


def simulate(seed, callback=None):
    world = World(seed)
    model = Phys(seed, world.obs)
    router = Routing()
    g = random(seed, 21)
    t = 0
    for episode, section, n, active, sw, span in schedule(seed):
        result = np.zeros((4, 7, 3), np.int64)
        for _ in range(n):
            focus = g.integers(729)
            model.predict(world.obs)
            p = router.predict(model.sensor([focus])[0])
            plan = g.integers(3)
            actual = (plan + (g.integers(1, 3) if g.random() < 0.25 else 0)) % 3
            model.commit(plan, actual)
            if callback:
                callback(t, n, router, p, actual)
            new, _, _ = world.step(actual, focus, 0)
            replacement = g.integers(3)
            erase = g.random() < 0.15
            if active is None or erase:
                y = np.full(4, replacement)
            else:
                y = world.naming[active, world.hidden[active, focus]]
            actual_p = p[:, :, actual]
            more = actual_p.max(-1) > 0.5
            result[:, :, 0] += actual_p.argmax(-1) == y[:, None]
            result[:, :, 1] += np.rint(
                -np.log(actual_p[np.arange(4)[:, None], np.arange(7), y[:, None]]) * 1e6
            ).astype(int)
            result[:, :, 2] += more
            router.update(new[focus], y)
            model.observe(new)
            t += 1
        if episode < 0:
            continue
        for i, w in enumerate(WORLDS):
            for j, method in enumerate(ARMS):
                a, b, c = result[i, j]
                yield dict(
                    seed=seed,
                    episode=episode + 1,
                    world=w,
                    switched=int(sw[i]),
                    section=SECTIONS[section],
                    arm=method,
                    n=n,
                    span=span,
                    hit=a,
                    loss=b,
                    confident=c,
                )
    assert model.steps == t == world.actions and (router.base.steps == t).all()
    np.testing.assert_allclose((router.a + router.wait).sum(-1), 1)
    np.testing.assert_allclose(router.model.sum(-1), 1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    assert 0 <= args.shard < args.parts
    for s in SEEDS[args.shard :: args.parts]:
        write(args.out / "return" / f"{s}.csv", simulate(s))
        print(s, "done", flush=True)
