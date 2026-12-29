"""How advice, execution and actual outcomes interact, one active decision at a time."""

import sys
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from cycle55 import ARMS, Loop, np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_save import write
finally:
    sys.path.pop(0)
from memory54 import World  # noqa: E402

SEEDS = tuple(range(5501, 5533))
CASES = ("rotate", "merge", "unrelated", "stable")
CUTS = (0, 1, 16, 64, 512, 1024, 1025, 1040, 1088, 1536, 2048)
WARM = 1024
FIELDS = ("hit_prior", "hit_sent", "goal", "edited", "nll_prior", "nll_sent", "trials", "move")


def rng(seed, i):
    return np.random.default_rng([55, seed, i])


class Inputs:
    def __init__(self, seed):
        n = WARM + CUTS[-1]
        self.focus = rng(seed, 1).integers(729, size=n)
        self.orders = rng(seed, 2).random((n, 3)).argsort(-1)
        self.goals = rng(seed, 3).integers(3, size=n)
        self.free = rng(seed, 4).integers(3, size=WARM)
        self.other = rng(seed, 5).integers(3, size=n)
        self.person = rng(seed, 6).integers(2)
        self.direction = rng(seed, 7).integers(1, 3)
        self.from_, self.to = rng(seed, 8).permutation(3)[:2]

    def act(self, name, t, suggestion):
        if t >= WARM + 1024 or t < WARM:
            return suggestion
        if name == "rotate":
            return (suggestion + self.direction) % 3
        if name == "merge" and suggestion == self.from_:
            return self.to
        if name == "unrelated":
            return self.other[t]
        return suggestion


def step(t, name, u, env, agent, forced=None, position=None):
    i = t + 1
    f = u.focus[t]
    plan, pr = agent.predict(i, f, u.goals[t], u.orders[t], forced)
    if position:
        agent = position(agent)
    r = u.act(name, t, plan)
    ps = agent.execute(i, r)
    if position:
        agent = position(agent)
    y, label, _ = env.step(r, f, u.person)
    agent.observe(i, y, label)
    if position:
        agent = position(agent)
    prior = int(pr.argmax() == label)
    sent = int(ps.argmax() == label)
    goal = int(u.goals[t] == label)
    return agent, (
        prior,
        sent,
        goal,
        int(r != plan),
        round(-np.log(pr[label]) * 1e6),
        round(-np.log(ps[label]) * 1e6),
        plan,
        r,
    )


def warm(seed):
    e = World(seed)
    a = Loop(seed, e.obs)
    u = Inputs(seed)
    for t in range(WARM):
        a, _ = step(t, "stable", u, e, a, u.free[t])
    assert a.finished == a.actuator.steps == a.net.steps == WARM
    return u, e, a


def episode(seed, state, case, arm, cuts=CUTS, probe=None):
    u, original, base = state
    a = deepcopy(base)
    a.arm = arm
    env = deepcopy(original)
    for j, k in enumerate(cuts[1:]):
        log = np.empty((k - cuts[j], len(FIELDS)), int)
        for t in range(cuts[j], k):
            a, log[t - cuts[j]] = step(WARM + t, case, u, env, a, position=probe)
        rec = dict(seed=seed, case=case, arm=arm, begin=cuts[j] + 1, end=k)
        rec.update(zip(FIELDS[:6], log.sum(0)[:6]))
        rec["edges"] = " ".join(map(str, np.bincount(3 * log[:, 6] + log[:, 7], minlength=9)))
        yield rec
    assert (
        a.finished
        == a.net.steps
        == a.actuator.steps
        == a.belief.steps[0]
        == env.actions
        == WARM + cuts[-1]
    )
    assert original.actions == base.finished == WARM


def all_conditions(seed):
    state = warm(seed)
    for c in CASES:
        for a in ARMS:
            yield from episode(seed, state, c, a)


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
        write(args.out / "run" / f"{s}.csv", all_conditions(s))
        print(s, "done", flush=True)
