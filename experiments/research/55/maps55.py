"""All 27 deterministic maps of a three-way proposal, plus a memoryless channel."""

from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path

from cycle55 import Executor
from run55 import WARM, np, warm, write

SEEDS = tuple(range(5533, 5557))
ALL = np.array(tuple(product(range(3), repeat=3)))
PATTERNS = np.concatenate((0.94 * np.eye(3)[ALL] + 0.02, np.full((1, 3, 3), 1 / 3)))
NAMES = ("rows", "routes", "all", "recent")
CUTS = (0, 1, 16, 64, 128)


class Alternate(Executor):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.weights = np.full(28, 1 / 28)
        self.latest = np.arange(3)

    def transition(self, arm):
        if self.name == "all":
            return (self.weights @ PATTERNS.reshape(28, 9)).reshape(3, 3)
        if self.name == "recent":
            return np.eye(3)[self.latest]
        return super().transition(self.name)

    def record(self, plan, action):
        super().record(plan, action)
        self.latest[plan] = action
        self.weights *= PATTERNS[:, plan, action]
        self.weights *= 0.995 / self.weights.sum()
        self.weights += 0.005 / 28


def simulate(seed, state, executor, key):
    u, old_world, old_model = state
    world = deepcopy(old_world)
    a = deepcopy(old_model)
    a.actuator = deepcopy(executor)
    a.arm = "rows"
    label = "random" if key == 27 else "m" + "".join(map(str, ALL[key]))
    rank = 0 if key == 27 else len(set(ALL[key]))
    seen = set()
    for b, end in enumerate(CUTS[1:]):
        result = dict(
            seed=seed,
            arm=executor.name,
            pattern=label,
            arity=rank,
            begin=CUTS[b] + 1,
            end=end,
            correct=0,
            after=0,
            goal=0,
            grid=0,
            chosen=0,
            exposed=0,
        )
        for j in range(CUTS[b], end):
            t = WARM + j
            ticket = t + 1
            estimates = a.actuator.transition(a.arm).argmax(-1)
            f = u.focus[t]
            plan, prior = a.predict(ticket, f, u.goals[t], u.orders[t])
            if key == 27:
                r = u.other[t]
            else:
                result["grid"] += np.sum(estimates == ALL[key])
                r = ALL[key, plan]
            seen.add(plan)
            result["chosen"] += int(estimates[plan] == r)
            result["exposed"] += int(len(seen) == 3)
            post = a.execute(ticket, r)
            y, d, _ = world.step(r, f, u.person)
            result["correct"] += int(prior.argmax() == d)
            result["after"] += int(post.argmax() == d)
            result["goal"] += int(u.goals[t] == d)
            a.observe(ticket, y, d)
        if key == 27:
            result["grid"] = ""
        result["coverage"] = len(seen)
        yield result
    assert world.actions == a.finished == a.actuator.steps == WARM + 128


def run(seed):
    state = warm(seed)
    for name in NAMES:
        driver = Alternate(name)
        for actual in state[0].free:
            driver.record(actual, actual)
        for key in range(28):
            yield from simulate(seed, state, driver, key)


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
        write(args.out / "maps" / f"{s}.csv", run(s))
        print(s, "done", flush=True)
