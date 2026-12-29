"""Rare codes. Cross frequency with transition rule, keep hidden labels out of training."""

from latent52 import CELLS, EYE, SHIFT, Future, Scene, encode, match_balance, np, rng, softmax
from run52 import CUTS, run_main

ARMS = ("plain", "sharp", "balance", "slow", "half", "hybrid", "direct")
WORLDS = ("symmetric", "rotating", "fixed_even", "fixed_rare")
SEEDS = tuple(range(5225, 5249))
FIELDS = ("n_major", "hit_major", "n_minor", "hit_minor", "single", "peak", "loss", "edited")


class Alternate(Future):
    def __init__(self, seed):
        super().__init__(seed, ARMS)
        self.history = np.full((3, 3), 1 / 3)

    def targets(self, next_x, permutation):
        del permutation
        out = softmax(
            (encode(next_x) @ self.teacher)
            / np.array([1, 0.25, 0.25, 0.25, 0.25, 0.25, 1])[:, None, None]
        )
        out[[2, 5]] = match_balance(out[[2, 5]])
        for i in range(3):
            slow = out[3].mean(0)
            out[3] /= self.history[i].clip(min=1e-20)
            out[3] /= out[3].sum(-1, keepdims=True).clip(min=1e-20)
            self.history[i] = 0.95 * self.history[i] + 0.05 * slow
            out[4] /= np.sqrt(out[4].sum(0, keepdims=True).clip(min=1e-20))
            out[4] /= out[4].sum(-1, keepdims=True).clip(min=1e-20)
        out[6] = EYE[next_x[:, 0]]
        out[5] = 0.75 * out[5] + 0.25 * out[6]
        return out


class World(Scene):
    def __init__(self, seed, name):
        super().__init__(seed, 3)
        self.big = rng(seed, 20).integers(3)
        self.skew = name in ("rotating", "fixed_rare")
        if name in ("fixed_even", "fixed_rare"):
            alt = rng(seed, 21).integers(3)
            self.effect = np.tile(np.arange(3), (3, 1))
            j = np.array([1, 2]) + self.big
            self.effect[alt, j % 3] = j[::-1] % 3
        self.hidden = self.draw()
        self.current = self.view()

    def draw(self):
        u = self.turns.random(CELLS)
        if self.skew:
            return (self.big + (u >= 0.8).astype(int) + (u >= 0.9)) % 3
        return (self.big + np.floor(3 * u).astype(int)) % 3

    def advance(self, r):
        self.big = self.effect[r, self.big]
        actual = self.effect[r, self.hidden[SHIFT]]
        mask = self.turns.integers(100, size=CELLS, dtype=np.int8) < 10
        self.hidden = np.where(mask, self.draw(), actual)
        self.current = self.view()
        return self.current


def one(seed, name, cuts=CUTS):
    env = World(seed, name)
    model = Alternate(seed)
    n = len(ARMS)
    planned = rng(seed, 5).integers(3, size=cuts[-1])
    edit = rng(seed, 6).choice(3, size=cuts[-1], p=(0.75, 0.125, 0.125))
    for b, end in enumerate(cuts[1:]):
        report = np.zeros((n, len(FIELDS)), np.int64)
        for t in range(cuts[b], end):
            _, future, read = model.predict(env.current)
            plan = planned[t]
            act = (plan + edit[t]) % 3
            model.commit(plan, act)
            pred = read[:, act]
            y = env.advance(act)
            majority = env.hidden == env.big
            good = pred == y[:, 0]
            peak = (
                np.bincount((future[:, act] + 3 * np.arange(n)[:, None]).ravel(), minlength=n * 3)
                .reshape(n, 3)
                .max(-1)
            )
            loss = model.receive(y, None)
            report += np.stack(
                (
                    np.full(n, majority.sum()),
                    (good & majority).sum(-1),
                    np.full(n, (~majority).sum()),
                    (good & ~majority).sum(-1),
                    peak == CELLS,
                    peak,
                    np.rint(loss * 1e6),
                    np.full(n, act != plan),
                ),
                axis=-1,
            ).astype(np.int64)
        for i, name_arm in enumerate(ARMS):
            row = dict(seed=seed, world=name, arm=name_arm, begin=cuts[b] + 1, end=end)
            row.update(zip(FIELDS, report[i]))
            yield row
    assert model.w.step == model.d.step == cuts[-1] and model.pending is None
    assert np.isfinite(model.w.w).all() and np.isfinite(model.d.w).all()


if __name__ == "__main__":
    run_main(SEEDS, WORLDS, one)
