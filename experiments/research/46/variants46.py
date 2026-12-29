"""Post-result comparisons. All choices precede the external response."""

from copy import deepcopy

from core46 import EPOCHS, RATE, TURNS, directions, initial, laws, np, rng, schedule, stimuli
from measure46 import elapsed, write_csv

NEW = tuple(range(4633, 4665))
NAMES = ("online", "plain", "local", "overwrite", "last", "counts", "archive")
RATES = (0, 10, 30, 60)
LENGTHS = (0, 8, 32, 128, 512, 3000)
A = len(NAMES)
ACTIVE = (0, 1, 2, 3, 6)


class Variants:
    def __init__(self, seeds):
        values = [initial(s) for s in seeds]
        self.n = len(seeds)
        self.ids = np.arange(self.n)
        self.h = np.stack([v[1] for v in values])
        self.readout = np.stack([v[3] for v in values])
        self.w = np.stack([v[2] for v in values])[None].repeat(len(ACTIVE), 0)
        dual = np.linalg.solve(self.h @ self.h.transpose(0, 2, 1), self.h)
        eye = np.eye(9)[None, :, :]
        assert np.max(np.abs(dual @ self.h.transpose(0, 2, 1) - eye)) < 1e-7
        pre = directions(self.h)
        self.step = np.stack(
            [RATE * pre, RATE * directions(self.h, None), RATE * dual, dual, RATE * pre]
        )
        self.latest = self._networks()[0].copy()
        self.start = self.latest.copy()
        self.counts = np.zeros((self.n, 9, 3))
        self.saved = np.zeros((self.n, 4, 25, 3))
        self.patterns = np.full((self.n, 4, 9), -1, dtype=np.int8)
        self.keys = np.zeros((self.n, 6), dtype=np.int64)
        self.answers = np.full((self.n, 6), -2, dtype=np.int8)
        self.streak = np.zeros(self.n, dtype=np.int64)
        self.clock = 0

    def _networks(self):
        return self.readout[self.ids[:, None], (self.h[None] @ self.w).argmax(-1)].astype("uint8")

    def predict(self):
        pred = np.empty((A, self.n, 9), np.uint8)
        pred[list(ACTIVE)] = self._networks()
        pred[4] = self.latest
        best = self.counts.max(-1)
        pred[5] = np.where(best > 0, self.counts.argmax(-1), self.start)
        return pred

    def receive(self, guess, key, outcome):
        """Archive triggers use only pre-outcome predictions and already observed replies."""
        if key.ndim == 1:
            key = np.broadcast_to(key, (A, self.n))
            outcome = np.broadcast_to(outcome, (A, self.n))
        pos = self.clock % 6
        self.keys[:, pos] = key[-1]
        self.answers[:, pos] = outcome[-1]
        self.clock += 1
        self.streak = (self.streak + 1) * (guess[-1, self.ids, key[-1]] == outcome[-1])
        # In the order newest to oldest, prefer an exact match to the last six events.
        miss = (guess[-1, self.ids[:, None], self.keys] != self.answers).sum(1)
        available = np.take_along_axis(self.patterns, self.keys[:, None, :], axis=2)
        match = (available == self.answers[:, None, :]).all(2)
        restore = match.any(1) & (miss >= 2)
        if restore.any():
            chosen = match.argmax(1)
            self.w[-1, restore] = self.saved[restore, chosen[restore]]
            self.streak[restore] = 0
        # The new observation is applied even on a restoration step.
        k = key[list(ACTIVE)]
        h = self.h[self.ids, k]
        v = self.step[np.arange(len(ACTIVE))[:, None], self.ids, k]
        expected = self.readout[None, :, :] == outcome[list(ACTIVE), :, None]
        error = expected - (h[..., None, :] @ self.w)[..., 0, :]
        self.w += v[..., None] * error[..., None, :]
        # Memory of the most recent result and discounted tally are non-neural controls.
        self.latest[self.ids, key[4]] = outcome[4]
        self.counts[self.ids, key[5]] *= 0.8
        self.counts[self.ids, key[5], outcome[5]] += 1
        opportunity = self.streak == 32
        saved = np.zeros(self.n, dtype=bool)
        if opportunity.any():
            now = self.readout[self.ids[:, None], (self.h @ self.w[-1]).argmax(-1)]
            saved = opportunity & ~(self.patterns == now[:, None, :]).all(2).any(1)
            if saved.any():
                self.saved[saved, 1:] = self.saved[saved, :-1]
                self.patterns[saved, 1:] = self.patterns[saved, :-1]
                self.saved[saved, 0] = self.w[-1, saved]
                self.patterns[saved, 0] = now[saved]
        return restore, saved


def produce(seeds=NEW, noise=0, novel=False, matched=None, until=TURNS):
    """World with one actual successor and optional unlabeled replacement."""
    stream = stimuli(seeds)
    world = laws(seeds)
    learners = Variants(seeds)
    n = len(seeds)
    idx = np.arange(n)
    u = np.broadcast_to(stream.first, (A, n)).copy()
    replacement = np.stack([rng(s, 7).integers(3, size=TURNS) for s in seeds], axis=1)
    masked = np.stack([rng(s, 6).integers(100, size=TURNS) for s in seeds], axis=1) < noise
    flow = {k: np.empty((until, A, n), np.uint8) for k in ("u", "key", "y", "sent", "plan")}
    flow["guess"] = np.empty((until + 1, A, n, 9), np.uint8)
    for k in ("restored", "saved"):
        flow[k] = np.empty((until, n), np.uint8)
    mode = np.array([2 if novel and i >= 6000 else schedule(i) for i in range(until)])
    for i in range(until):
        p = learners.predict()
        flow["guess"][i] = p
        if matched is None:
            reachable = p.reshape(A, n, 3, 3)[np.arange(A)[:, None], idx, u]
            intended = (
                stream.preferences[i, None] + 3 * (reachable != stream.goals[i, None, :, None])
            ).argmin(-1)
            sent = (intended + stream.offsets[i]) % 3
        else:
            intended = np.broadcast_to(matched["plan"][i, 0], u.shape)
            sent = np.broadcast_to(matched["sent"][i, 0], u.shape)
        key = 3 * u + sent
        flow["u"][i], flow["key"][i], flow["sent"][i], flow["plan"][i] = u, key, sent, intended
        clean = world[mode[i], idx, key]
        y = np.where(masked[i], replacement[i], clean)
        if matched is not None:
            assert (y == matched["y"][i, 0]).all()
        flow["y"][i] = y
        flow["restored"][i], flow["saved"][i] = learners.receive(p, key, y)
        u = y
    flow["guess"][-1] = learners.predict()
    assert np.array_equal(flow["u"][1:], flow["y"][:-1])
    assert np.array_equal(flow["guess"][:, 3], flow["guess"][:, 4])
    return flow, mode, stream, world, masked[:until]


def changes(flow, mode, world):
    correct = world[mode][:, None, :, :]
    pred = flow["guess"]
    left = pred[:-1] == correct
    right = pred[1:] == correct
    old = np.take_along_axis(left, flow["key"][..., None], -1)[..., 0]
    new = np.take_along_axis(right, flow["key"][..., None], -1)[..., 0]
    return dict(
        fixed_own=(~old & new),
        hurt_own=(old & ~new),
        fixed_others=((~left & right).sum(-1) - (~old & new)),
        hurt_others=((left & ~right).sum(-1) - (old & ~new)),
    )


def rows(bundle, group, seeds=NEW, noise=0):
    flow, mode, stream, world, masked = bundle
    pred = flow["guess"][:-1]
    correct = (pred == world[mode][:, None, :, :]).sum(-1, dtype=np.uint8)
    actual = np.take_along_axis(pred, flow["key"][..., None], -1)[..., 0]
    observed = actual == flow["y"]
    achieved = stream.goals[: len(correct), None, :] == flow["y"]
    costs = changes(flow, mode, world)
    for phase, s, e in EPOCHS:
        if s >= len(correct):
            break
        duration = min(e, len(correct)) - s
        spans = {"total": slice(s, e), "early": slice(s, s + 64), "tail": slice(e - 256, e)}
        recover = elapsed(correct[s:e])
        for a, name in enumerate(NAMES):
            for j, seed in enumerate(seeds):
                record = dict(
                    group=group,
                    seed=seed,
                    arm=name,
                    noise=noise,
                    phase=phase,
                    turns=duration,
                    replaced=int(masked[s:e, j].sum()),
                    wait=int(recover[a, j]) if recover[a, j] >= 0 else "",
                )
                for tag, section in spans.items():
                    record[tag] = int(correct[section, a, j].sum())
                record["observed"] = int(observed[s:e, a, j].sum())
                record["goal"] = int(achieved[s:e, a, j].sum()) if group != "shared" else ""
                record["goal64"] = int(achieved[s : s + 64, a, j].sum()) if group != "shared" else ""
                for key, v in costs.items():
                    record[key] = int(v[s:e, a, j].sum())
                    record[key + "64"] = int(v[s : s + 64, a, j].sum())
                for k in ("restored", "saved"):
                    record[k] = int(flow[k][s:e, j].sum()) if name == "archive" else ""
                yield record


def mapping(world, src, dst):
    # Column permutation, fixed before playback, independent of feedback examples.
    if src == dst:
        return np.broadcast_to(np.arange(3), (world.shape[1], 3))
    ref = world[src, :, :3]
    target = world[dst, :, :3]
    permutation = (target[:, None, :] == ref[:, :, None]).argmax(-1)
    assert np.array_equal(
        np.take_along_axis(world[dst].reshape(-1, 3, 3), permutation[:, None, :], 2),
        world[src].reshape(-1, 3, 3),
    )
    return permutation


def consume(agent, flow, world, begin, end, destination):
    idx = np.arange(agent.n)
    path = np.empty((end - begin, A, agent.n), np.uint8)
    maps = [mapping(world, i, destination) for i in (0, 1)]
    restores = np.zeros((end - begin, agent.n), dtype=np.uint8)
    for k, tick in enumerate(range(begin, end)):
        u = flow["u"][tick, 0]
        sent = maps[schedule(tick)][idx, flow["sent"][tick, 0]]
        key = 3 * u + sent
        truth = flow["y"][tick, 0]
        assert (truth == world[destination, idx, key]).all()
        p = agent.predict()
        path[k] = (p == world[destination, None, :, :]).sum(-1)
        restores[k], _ = agent.receive(p, key, truth)
    return path, restores


def histories(bundle, seeds=NEW):
    flow, _, _, world, _ = bundle
    for history in (0, 2):
        agent = Variants(seeds)
        consume(agent, flow, world, 0, 3000, history)
        prev = 0
        for length in LENGTHS:
            consume(agent, flow, world, 3000 + prev, 3000 + length, 1)
            prev = length
            for test in (0, 2):
                branch = deepcopy(agent)
                counts, restored = consume(branch, flow, world, 3000 + length, 3064 + length, test)
                for i, name in enumerate(NAMES):
                    for j, s in enumerate(seeds):
                        yield dict(
                            seed=s,
                            arm=name,
                            history="AC"[history // 2],
                            test="AC"[test // 2],
                            common=length,
                            initial=int(counts[0, i, j]),
                            first8=int(counts[:8, i, j].sum()),
                            first64=int(counts[:, i, j].sum()),
                            restored=int(restored[:, j].sum()) if i == 6 else "",
                        )


def supplement(out):
    original = produce()
    write_csv(out / "intervention.csv", rows(original, "live"))
    print("new cohort", flush=True)
    shared = produce(matched=original[0])
    write_csv(out / "shared.csv", rows(shared, "shared"))
    del shared
    print("same experience", flush=True)
    new = produce(novel=True)
    for key in ("u", "plan", "sent", "guess"):
        assert np.array_equal(original[0][key][:6001], new[0][key][:6001])
    write_csv(out / "novel.csv", rows(new, "novel"))
    del new
    print("unseen switch", flush=True)
    write_csv(out / "history.csv", histories(original))
    print("crossed histories", flush=True)

    def series():
        for noise in RATES[1:]:
            yield from rows(produce(noise=noise), "live", noise=noise)
            print("noise", noise, flush=True)

    write_csv(out / "noise.csv", series())
