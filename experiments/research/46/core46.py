"""Numerical online interaction. No rules, rewards or future inputs enter Learners."""

import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "45"))
try:
    from cubes import NEAR as NEAR
    from cubes import OFFSETS as OFFSETS
    from cubes import N as N
    from cubes import Pair, direction, t
    from cubes import trits as trits
finally:
    sys.path.pop(0)

import numpy as np

SEEDS = tuple(range(4601, 4633))
ARMS = ("online", "plain", "frozen", "echo", "mistimed", "planned", "delayed", "last")
M = len(ARMS)
TURNS = 10000
HALVES = (("first", slice(0, 16)), ("repeat", slice(16, 32)))
EPOCHS = (("start", 0, 3000), ("switch", 3000, 6000), ("return", 6000, 10000))
WAIT = 32
RATE = 0.6
HERE = Path(__file__).resolve().parent


def rng(seed, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, stream])))


def routes(seed):
    """Nine inputs are (u,r) in lexicographic order, represented by digits 0..2."""
    return Pair(seed, "given", direction(seed)).double().eval()


@t.no_grad()
def initial(seed):
    net = routes(seed)
    values = t.arange(9)
    raw = t.stack((values // 3 - 1, values % 3 - 1, t.zeros_like(values)), 1).double()
    features = t.cat((net.inner[:2](raw), t.ones(9, 1, dtype=t.double)), 1)
    weights = t.cat((net.inner[-1].weight.T, net.inner[-1].bias[None, :]), 0)
    perm = rng(seed, 0).permutation(3)
    # Calibrate only the three possible wire symbols. No examples from the world.
    receive = t.cat((t.eye(3, dtype=t.double), t.zeros(3, 1, dtype=t.double)), 1)
    h = t.cat((net.outer[:2](receive), t.ones(3, 1, dtype=t.double)), 1)
    w = t.linalg.lstsq(h, t.eye(3, dtype=t.double)[perm], driver="gelsd").solution
    net.outer[-1].weight.copy_(w[:-1].T)
    net.outer[-1].bias.copy_(w[-1])
    assert np.array_equal(net.outer(receive).argmax(-1).numpy(), perm)
    return net, features.numpy(), weights.numpy(), perm


def directions(h, ridge=0.02):
    # Only the alphabet and fixed hidden features, never the values of the latent rule.
    v = (
        h
        if ridge is None
        else np.linalg.solve(
            h.transpose(0, 2, 1) @ h + ridge * np.eye(h.shape[-1]), h.transpose(0, 2, 1)
        ).transpose(0, 2, 1)
    )
    v = v / (h * v).sum(-1, keepdims=True)
    assert np.max(np.abs((h * v).sum(-1) - 1)) < 1e-10
    return v


class Learners:
    """Models are batched over arms and seeds. Each updates its own weights."""

    def __init__(self, seeds):
        start = [initial(seed) for seed in seeds]
        self.seeds = tuple(seeds)
        self.n = len(seeds)
        self.idx = np.arange(self.n)
        self.active = ARMS.index("last")
        assert self.active == M - 1
        self.h = np.stack([s[1] for s in start])
        self.W = np.repeat(np.stack([s[2] for s in start])[None], M, axis=0)
        self.readout = np.stack([s[3] for s in start])
        self.V = directions(self.h)
        self.raw = directions(self.h, None)
        self.memory = self._project()[-1].copy()
        self.pending = deque()
        self.count = 0

    def _project(self):
        code = (self.h[None] @ self.W).argmax(-1)
        return self.readout[self.idx[:, None], code].astype("uint8")

    def predict(self):
        proposed = self._project()
        proposed[-1] = self.memory
        return proposed

    def observe(self, u, planned, executed, following):
        # One transition only. The delayed control uses its original (input,actual reply) key.
        u, planned, executed, following = (
            np.asarray(a, dtype=np.int64) for a in (u, planned, executed, following)
        )
        assert u.shape == planned.shape == executed.shape == following.shape == (M, self.n)
        keys = 3 * u + executed
        labels = following.copy()
        p = ARMS.index("planned")
        keys[p] = 3 * u[p] + planned[p]
        e = ARMS.index("echo")
        labels[e] = executed[e]
        bad = ARMS.index("mistimed")
        labels[bad] = u[bad]
        d = ARMS.index("delayed")
        self.pending.append((keys[d].copy(), labels[d].copy()))
        if len(self.pending) > WAIT:
            keys[d], labels[d] = self.pending.popleft()
        used = np.ones(M, dtype=bool)
        used[ARMS.index("frozen")] = False
        used[bad] = self.count > 0
        used[d] = self.count >= WAIT
        samples = keys[:-1]
        h = self.h[self.idx, samples]
        v = self.V[self.idx, samples]
        plain = ARMS.index("plain")
        v[plain] = self.raw[self.idx, samples[plain]]
        actual = h[..., None, :] @ self.W[:-1]
        target = self.readout[None, :, :] == labels[:-1, :, None]
        error = target - actual[..., 0, :]
        delta = RATE * v[..., None] * error[..., None, :]
        delta[~used[:-1]] = 0
        before = self.W[:-1].copy()
        self.W[:-1] += delta
        changed = np.empty_like(u, dtype=bool)
        changed[:-1] = (before != self.W[:-1]).any(axis=(-2, -1))
        old = self.memory[self.idx, keys[-1]]
        changed[-1] = old != labels[-1]
        self.memory[self.idx, keys[-1]] = labels[-1]
        self.count += 1
        return used, changed


@dataclass
class Stream:
    first: np.ndarray
    goals: np.ndarray
    preferences: np.ndarray
    offsets: np.ndarray


def stimuli(seeds, steps=TURNS):
    initial_state = []
    goals = []
    pref = []
    offsets = []
    for seed in seeds:
        initial_state.append(rng(seed, 1).integers(3))
        goals.append(rng(seed, 2).integers(3, size=steps))
        pref.append(rng(seed, 3).random((steps, 3)).argsort(1))
        # Changes by +1 or -1; the controller cannot see this before committing a reply.
        offsets.append(rng(seed, 4).choice([0, 1, 2], p=[0.75, 0.125, 0.125], size=steps))
    return Stream(
        np.asarray(initial_state), np.stack(goals, 1), np.stack(pref, 1), np.stack(offsets, 1)
    )


def laws(seeds):
    tables = []
    for seed in seeds:
        g = rng(seed, 5)
        a = g.permutation(3)[(g.permutation(3)[:, None] + g.permutation(3)[None, :]) % 3]
        i, j, k = g.permutation(3)
        b = a.copy()
        b[:, [i, j]] = b[:, [j, i]]
        c = b.copy()
        c[:, [j, k]] = c[:, [k, j]]
        assert np.count_nonzero(a != b) == np.count_nonzero(c != b) == 6
        tables.append(np.stack((a, b, c)).reshape(3, 9))
    return np.stack(tables, axis=1).astype("uint8")


def select(pred, u, goal, rank):
    n = pred.shape[1]
    possible = pred.reshape(M, n, 3, 3)[np.arange(M)[:, None], np.arange(n), u]
    return (rank[None, :, :] + 3 * (possible != goal[None, :, None])).argmin(-1)


def schedule(turn):
    return int(3000 <= turn < 6000)


def run(
    seeds,
    stream,
    world,
    *,
    recorded=None,
    agent=None,
    start=0,
    stop=None,
    epochs=schedule,
    checkpoint=None,
    observer=None,
):
    """No test score or hypothetical outcome is computed here. Record before observing."""
    if agent is None:
        assert start == 0
        agent = Learners(seeds)
        u = np.broadcast_to(stream.first, (M, len(seeds))).copy()
    else:
        assert agent.count == start and checkpoint is not None
        u = checkpoint.copy()
    stop = len(stream.goals) if stop is None else stop
    dims = (stop - start, M, len(seeds))
    store = {k: np.empty(dims, np.uint8) for k in ("u", "plan", "execute", "following", "changed")}
    store["guess"] = np.empty((*dims, 9), np.uint8)
    store["used"] = np.empty((stop - start, M), np.uint8)
    site = np.arange(len(seeds))
    for j in range(stop - start):
        tick = start + j
        if observer is not None:
            observer(tick, agent, u)
        expect = agent.predict()
        store["guess"][j] = expect
        store["u"][j] = u
        if recorded is None:
            intent = select(expect, u, stream.goals[tick], stream.preferences[tick])
            sent = (intent + stream.offsets[tick]) % 3
            store["plan"][j], store["execute"][j] = intent, sent
            # The environment has access to the current state and EXECUTED action only.
            following = world[epochs(tick), site, 3 * u + sent].astype(np.int64)
        else:
            assert np.array_equal(u[0], recorded["u"][tick, 0]) and np.all(u == u[0])
            intent, sent, following = (
                np.broadcast_to(recorded[k][tick, 0], u.shape)
                for k in ("plan", "execute", "following")
            )
            store["plan"][j], store["execute"][j] = intent, sent
        store["following"][j] = following
        used, changed = agent.observe(u, intent, sent, following)
        store["used"][j], store["changed"][j] = used, changed
        # This exact observation is the next input, including when all weights are frozen.
        u = following
    assert np.isfinite(agent.W).all()
    assert np.array_equal(store["u"][1:], store["following"][:-1])
    return store, agent, u
