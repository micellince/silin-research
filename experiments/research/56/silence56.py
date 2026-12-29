"""An objection may be much more informative than its absence."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from clue56 import CELLS, EYE, PARTS, WARM, M, N, Timing, np, read_distance, start, stream, write

SEEDS = tuple(range(5657, 5689))
CASES = ("correct", "rare", "unrelated")
ARMS = ("approve", "skip", "calibrated", "uncertain")
RATES = np.array([[0.003, 0.03], [0.0003, 0.003], [0.02, 0.02]])
# Conditional probabilities assumed by the estimator, given sensor agreement.
RESPONSE = RATES @ np.array([[0.9, 0.05], [0.1, 0.95]])


class Evidence:
    def __init__(self, arm, known=None):
        self.arm = arm
        self.steps = self.changed = 0
        self.p = np.full((3, M), 1 / (3 * M))
        if arm == "calibrated":
            self.p[:] = 0
            self.p[known] = 1 / M
        elif known is not None:
            raise ValueError("no access to true rate")
        self.totals = self.p.sum(0)

    def next(self, position, grid, new_position):
        hint = read_distance(position, new_position)
        if hint is True:
            raise ValueError("no such receipt")
        objection = hint is False
        self.steps += 1
        if self.arm == "skip" and not objection:
            return
        aligned = EYE[grid[position]].ravel()
        if self.arm in ("approve", "skip"):
            positive = 0.2 + 0.6 * aligned
            self.p *= 1 - positive if objection else positive
            self.p = 0.995 * self.p / self.p.sum() + 0.005 / self.p.size
        else:
            prob = np.where(aligned[None, :] > 0, RESPONSE[:, 0, None], RESPONSE[:, 1, None])
            self.p *= prob if objection else 1 - prob
            self.p /= self.p.sum()
        self.changed += 1
        self.totals = self.p.sum(0)

    def choice(self, readings, rank):
        score = readings.reshape(3, M) @ self.totals
        p = int((score.round(12) - rank * 1.0e-14).argmax())
        return p, float(0.625 * score[p] + 0.125 * score.sum())


def signal(u, v, objections, t, env, i, r, case):
    grid, _, _ = env.step(r, i, u.which)
    old = bool(env.hidden[u.which, i] == u.goals[0])
    met = bool(env.hidden[1 - u.which, i] == u.goals[1])
    objection = objections[t] < RATES[case, int(not met)]
    span = 2 if objection else v.span[t]
    j = int((i + (span if u.direct[t] < (3 if old else 1) else -span)) % CELLS)
    return grid, j, met, bool(objection)


def trial(seed, state, v, objections, k, name, cuts=PARTS):
    u, w, actors, _ = state
    env = deepcopy(w)
    a = deepcopy(actors["both"])
    inbox = Evidence(name, k if name == "calibrated" else None)
    i = a.i
    x = a.reading
    for b, end in enumerate(cuts[1:]):
        out = dict(
            seed=seed,
            case=CASES[k],
            arm=name,
            begin=cuts[b] + 1,
            end=end,
            edited=0,
            events=0,
            false_alarm=0,
            missed=0,
            goal=0,
            forecast=0,
            square=0,
            updates=0,
            mass=0,
        )
        before = inbox.changed
        for t in range(WARM + cuts[b], WARM + end):
            a.physical.predict(x)
            readings = a.physical.sensor([i])[0]
            plan, prob = inbox.choice(readings, u.ranks[t])
            issued = u.reply(t, plan)
            a.physical.commit(plan, issued)
            out["mass"] += round(inbox.totals.max() * 1.0e6)
            y, j, met, objection = signal(u, v, objections, t, env, i, issued, k)
            out["edited"] += int(issued != plan)
            out["events"] += int(objection)
            out["false_alarm"] += int(objection and met)
            out["missed"] += int(not objection and not met)
            out["goal"] += int(met)
            out["forecast"] += round(prob * 1.0e6)
            out["square"] += round((prob - met) ** 2 * 1.0e6)
            a.physical.observe(y)
            inbox.next(i, y, j)
            x, i = y, j
        out["updates"] = inbox.changed - before
        assert inbox.steps == end and a.physical.steps == env.actions == WARM + end
        yield out


def run(seed):
    state = start(seed)
    v = Timing(seed)
    draws = stream(seed, 23).random(N)
    for k in range(len(CASES)):
        for arm in ARMS:
            yield from trial(seed, state, v, draws, k, arm)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    assert 0 <= a.shard < a.parts
    for s in SEEDS[a.shard :: a.parts]:
        write(a.out / "silence" / (str(s) + ".csv"), run(s))
        print(s, "done", flush=True)
