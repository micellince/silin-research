"""What to change when a correct model receives unreliable observations."""

from argparse import ArgumentParser
from collections import deque
from pathlib import Path

from cubes49 import CELLS, LR, PERMS, initialization, loss_grad, np, rng, softmax
from run49 import choose, neighbors, response, rules, stimuli, write

SEEDS = tuple(range(4951, 4975))
CASES = {
    "calm": ("calm", 15),
    "noise60": ("calm", 60),
    "noise825": ("calm", 82.5),
    "erased": ("calm", 100),
    "field": ("field", 15),
    "code": ("code", 15),
    "both": ("both", 15),
    "field60": ("field", 60),
}
ARMS = ("steady", "high", "low", "check", "trial")
EVENTS = ("reset", "calibrate", "restore", "challenge", "promote")
WARM = 1024
TEST = 1024
TOTAL = 1280
TAGS = ("obs", "clean", "goal", "point", *EVENTS)
CUTS = (0, 1, 16, 128, 768, 1024, 1025, 1040, 1152, 1280)
REQUIRE = 1 / 3 + 0.06


class Parameters:
    def __init__(self, seed, n=1):
        self.n = n
        self.idx = np.arange(n)
        x, y, _ = initialization(seed)
        self.w = np.repeat(x[None], n, 0)
        self.d = np.repeat(y[None], n, 0)
        self.mw = np.zeros_like(self.w)
        self.vw = np.zeros_like(self.w)
        self.md = np.zeros_like(self.d)
        self.vd = np.zeros_like(self.d)
        self.age = np.zeros(n, np.int64)

    def copy(self, idx, other, j=0):
        for a in ("w", "d", "mw", "vw", "md", "vd", "age"):
            getattr(self, a)[idx] = getattr(other, a)[j]

    def calibrate(self, i, r, row):
        self.d[i, r] = row
        self.md[i, r] = 0
        self.vd[i, r] = 0

    def encode(self, x):
        return (x @ self.w).argmax(-1)

    def observe(self, x, r, y):
        p = softmax(x @ self.w)
        dw, dd = loss_grad(x, p, self.d[self.idx, r], y)
        all_d = np.zeros_like(self.d)
        all_d[self.idx, r] = dd
        self.age += 1
        for v, m, s, g in [(self.w, self.mw, self.vw, dw), (self.d, self.md, self.vd, all_d)]:
            shape = (len(m),) + (1,) * (g.ndim - 1)
            m *= 0.90
            m += 0.10 * g
            s *= 0.99
            s += 0.01 * g * g
            v -= (
                LR
                / (1 - 0.90 ** self.age.astype(float)).reshape(shape)
                * m
                / (np.sqrt(s / (1 - 0.99 ** self.age.astype(float)).reshape(shape)) + 1e-8)
            )


def mapping(z, y, threshold, split):
    table = np.bincount(z * 3 + y, minlength=9).reshape(3, 3)
    if split:
        halves = np.stack(
            [np.bincount(z[i::2] * 3 + y[i::2], minlength=9).reshape(3, 3) for i in (0, 1)]
        )
        fit = halves[:, np.arange(3), PERMS].sum(2)
        validation = fit[np.arange(2), fit[::-1].argmax(-1)] / halves.sum((1, 2))
        if validation.min() < threshold:
            return None
    elif table[np.arange(3), PERMS].sum(-1).max() < threshold * CELLS:
        return None
    v = np.log(table + 1.0)
    return v - v.mean(-1, keepdims=True)


def retained(match, level, split):
    if split:
        return match[::2].mean() >= level and match[1::2].mean() >= level
    return match.mean() >= level


def act(net, x, focus, goal, preference, edit):
    z = net.encode(x)
    heads = net.d.argmax(-1)
    options = heads[net.idx, :, z[:, focus]]
    plan = choose(options, goal, preference)
    sent = (plan + edit) % 3
    return sent, z, heads[net.idx[:, None], sent[:, None], z]


class Learners:
    def __init__(self, seed, trained):
        self.seed = seed
        self.cold = Parameters(seed)
        self.base = trained
        self.online = Parameters(seed, len(ARMS))
        self.online.copy(slice(None), trained)
        self.allow = np.ones(len(ARMS), bool)
        self.streaks = np.zeros(len(ARMS), int)
        self.length = np.zeros(len(ARMS), int)
        self.avg = np.zeros((48, len(ARMS)))
        self.steps = 0
        self.challenger = None
        self.history = deque(maxlen=8)

    def receive(self, x, r, z, pred, y):
        events = np.zeros((len(EVENTS), len(ARMS)), np.int64)
        hit = pred == y
        self.avg[self.steps % 48] = hit.mean(-1)
        self.steps += 1
        self.length += 1
        self.allow |= (self.length >= 48) & (self.avg.mean(0) > 0.82)
        trial = len(ARMS) - 1
        if self.challenger is not None:
            candidate = self.challenger
            route = candidate.encode(x[trial:])[0]
            expected = candidate.d[0, r[trial]].argmax(1)[route]
            self.history.append(((expected == y[trial]).mean(), hit[trial].mean()))
            if len(self.history) == 8:
                new, old = np.mean(self.history, axis=0)
                if new >= 0.42 and new >= old + 0.06:
                    self.online.copy(trial, candidate)
                    self.challenger = None
                    events[4, trial] = 1
                    self.streaks[trial] = 0
        for i, arm in enumerate(ARMS):
            if i == 0 or not self.allow[i] or events[4, i]:
                continue
            split = arm in ("trial", "check")
            level = REQUIRE if split else (0.8 if arm == "high" else 0.45)
            if retained(hit[i], level if split else (0.70 if arm == "high" else 0.45), split):
                self.streaks[i] = 0
                continue
            a = r[i]
            remap = mapping(z[i], y[i], level, split)
            if remap is not None:
                self.online.calibrate(i, a, remap)
                self.streaks[i] = 0
                events[1, i] = 1
                continue
            past = self.base.encode(x[i : i + 1])[0]
            row = mapping(past, y[i], level, split)
            if row is not None:
                self.online.copy(i, self.base)
                old = self.base.d[0, a].argmax(-1)[past]
                if not retained(old == y[i], level, split):
                    self.online.calibrate(i, a, row)
                    events[1, i] = 1
                events[2, i] = 1
                self.streaks[i] = 0
                continue
            self.streaks[i] += 1
            if split and self.streaks[i] < 3:
                continue
            if arm == "trial":
                if self.challenger is None:
                    self.challenger = Parameters(self.seed)
                    self.history.clear()
                    events[3, i] = 1
                continue
            self.online.copy(i, self.cold)
            self.allow[i] = False
            self.streaks[i] = 0
            self.length[i] = 0
            events[0, i] = 1
        self.online.observe(x, r, y)
        if self.challenger is not None:
            self.challenger.observe(x[trial:], r[trial:], y[trial:])
        return events


def warm(seed, scene):
    w, p = rules(seed, "calm")
    model = Parameters(seed)
    state = scene.initial[None]
    for t in range(WARM):
        x = neighbors(state)
        r, _, _ = act(
            model, x, scene.sample[t, 0], scene.goals[t], scene.preference[t], scene.offsets[t]
        )
        y = np.where(scene.masked[t], scene.random[t], response(x, r, p[0], w[0])[1])
        model.observe(x, r, y)
        state = y
    return model, state


def case(seed, name, scene, trained, state, mask, probe=None):
    kind, noise = CASES[name]
    w, p = rules(seed, kind)
    state = np.repeat(state, len(ARMS), 0)
    learners = Learners(seed, trained)
    log = np.empty((TOTAL, len(TAGS), len(ARMS)), np.int64)
    for tick in range(TOTAL):
        t = WARM + tick
        x = neighbors(state)
        focus = scene.sample[t, 0]
        r, z, pred = act(
            learners.online, x, focus, scene.goals[t], scene.preference[t], scene.offsets[t]
        )
        b = int(tick < TEST)
        _, clean = response(x, r, p[b], w[b])
        y = np.where(mask[tick] < noise / 100 if b else scene.masked[t], scene.random[t], clean)
        if probe is not None:
            probe(tick, x, r, z, pred, y)
        log[tick, 0] = (pred == y).sum(-1)
        log[tick, 1] = (pred == clean).sum(-1)
        log[tick, 2] = y[:, focus] == scene.goals[t]
        log[tick, 3] = pred[:, focus] == y[:, focus]
        log[tick, 4:] = learners.receive(x, r, z, pred, y)
        state = y
    assert np.isfinite(learners.online.w).all() and np.isfinite(learners.online.d).all()
    return log


def rows(seed):
    scene = stimuli(seed, WARM + TOTAL)
    trained, original = warm(seed, scene)
    mask = rng(seed, 99).random((TEST, CELLS))
    stored = (trained.w.copy(), trained.d.copy())
    for name in CASES:
        log = case(seed, name, scene, trained, original, mask)
        assert np.array_equal(stored[0], trained.w) and np.array_equal(stored[1], trained.d)
        for lo, hi in zip(CUTS, CUTS[1:]):
            summary = log[lo:hi].sum(0)
            for j, arm in enumerate(ARMS):
                r = dict(seed=seed, world=name, arm=arm, begin=lo + 1, end=hi)
                r.update(zip(TAGS, summary[:, j]))
                yield r


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    assert 0 <= args.shard < args.parts
    for s in SEEDS[args.shard :: args.parts]:
        write(args.out / "trust" / (str(s) + ".csv"), rows(s))
        print(s, "done", flush=True)
