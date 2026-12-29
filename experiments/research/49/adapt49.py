"""Use the relationship between the hard code and the actual result to localize a change."""

from argparse import ArgumentParser
from pathlib import Path

from cubes49 import CELLS, LR, PERMS, initialization, loss_grad, np, rng, softmax
from run49 import SIZE, SLICES, STEPS, choose, neighbors, response, rules, stimuli, write

SEEDS = tuple(range(4925, 4949))
WORLDS = ("field", "code", "both", "calm", "disturb", "independent")
ARMS = ("baseline", "bound", "reset", "row", "restore", "random")
M = len(ARMS)
B = M * 2
IDS = np.arange(B)
BACKUP = 4
WINDOW = 48
TRACK = (
    "observed",
    "goal",
    "point",
    "activation",
    "stores",
    "resets",
    "rows",
    "restores",
    "confidence",
    "dominant",
)
TAGS = TRACK[3:8]


def fit(code, arrived):
    # No genuine latent labels. All six code-to-successor correspondences are legal.
    table = np.bincount(3 * code + arrived, minlength=9).reshape(3, 3)
    best = table[np.arange(3), PERMS].sum(-1).max()
    if best < 0.80 * CELLS:
        return None
    v = np.log(table + 1.0)
    return v - v.mean(-1, keepdims=True)


class Adaptive:
    def __init__(self, seed):
        enc, dec, _ = initialization(seed)
        self.initial = (enc, dec)
        self.enc = np.broadcast_to(enc, (B, *enc.shape)).copy()
        self.dec = np.broadcast_to(dec, (B, *dec.shape)).copy()
        self.memenc = [np.zeros_like(self.enc) for _ in range(2)]
        self.memdec = [np.zeros_like(self.dec) for _ in range(2)]
        self.age = np.zeros(B, np.int64)
        self.recent = np.zeros((WINDOW, B), np.int64)
        self.elapsed = np.zeros(B, np.int64)
        self.clock = 0
        self.armed = np.zeros(B, bool)
        self.recorded = np.zeros(B, bool)
        self.archive = [[] for _ in range(B)]
        self.pending = None

    def predict(self, x, focus):
        if self.pending is not None:
            raise RuntimeError("No outcome")
        raw = x @ self.enc
        code = raw.argmax(-1)
        matrix = self.dec.argmax(-1)
        self.pending = (x, raw, code, matrix)
        return matrix[IDS, :, code[:, focus]]

    def commit(self, sent):
        if self.pending is None or len(self.pending) != 4:
            raise RuntimeError("No forecast")
        x, raw, code, matrix = self.pending
        pred = matrix[IDS[:, None], sent[:, None], code]
        self.pending = (x, raw, code, pred, sent.copy())
        return pred

    def reset(self, i, params):
        self.enc[i], self.dec[i] = params
        for part in self.memenc + self.memdec:
            part[i] = 0
        self.age[i] = 0

    def calibrate(self, i, sent, row):
        self.dec[i, sent] = row
        for pair in self.memdec:
            pair[i, sent] = 0

    def adjust(self, i, received, flags):
        arm = ARMS[i // 2]
        x, _, code, _, sent = self.pending
        a = sent[i]
        flags[0, i] = 1
        if arm in ("row", "restore", "random"):
            perm = fit(code[i], received)
            if perm is not None:
                self.calibrate(i, a, perm)
                flags[3, i] = 1
                return
            if arm == "row":
                return
        if arm in ("restore", "random"):
            for w, d in self.archive[i]:
                test = w.copy()
                if arm == "random":
                    test[:-1] = np.roll(test[:-1], 1, axis=0)
                oldcode = (x[i] @ test).argmax(-1)
                perm = fit(oldcode, received)
                if perm is None:
                    continue
                self.reset(i, (test, d))
                flags[4, i] = 1
                older = d[a].argmax(-1)[oldcode]
                if (older == received).sum() < 0.80 * CELLS:
                    self.calibrate(i, a, perm)
                    flags[3, i] = 1
                return
        self.reset(i, self.initial)
        self.armed[i] = False
        flags[2, i] = 1

    def learn(self, y):
        if self.pending is None or len(self.pending) != 5:
            raise RuntimeError("Not committed")
        x, raw, code, pred, sent = self.pending
        observed = (pred == y).sum(-1)
        flags = np.zeros((len(TAGS), B), np.int64)
        self.recent[self.clock % WINDOW] = observed
        self.elapsed += 1
        self.clock += 1
        eligible = (
            (self.elapsed >= WINDOW)
            & (self.recent.sum(0) > 0.82 * CELLS * WINDOW)
            & (observed >= 0.70 * CELLS)
        )
        keep = eligible & ~self.recorded & (IDS >= 8)
        for i in np.flatnonzero(keep):
            self.archive[i].insert(0, (self.enc[i].copy(), self.dec[i].copy()))
            del self.archive[i][BACKUP:]
            self.recorded[i] = True
            flags[1, i] = 1
        self.armed |= eligible
        difference = self.armed & (observed < 0.70 * CELLS) & (IDS >= 4)
        for i in np.flatnonzero(difference):
            self.adjust(i, y[i], flags)
            self.elapsed[i] = 0
            self.recorded[i] = False
        before = softmax(raw)
        confidence = np.rint(10000 * before.max(-1).mean(1)).astype(np.int64)
        if difference.any():
            # Recompute gradients on the same *arrived* example only. Never touch earlier scores.
            before[difference] = softmax(x[difference] @ self.enc[difference])
        de, dd = loss_grad(x, before, self.dec[IDS, sent], y)
        full = np.zeros_like(self.dec)
        full[IDS, sent] = dd
        self.age += 1
        s1 = 1 - 0.9 ** self.age.astype(float)
        s2 = 1 - 0.99 ** self.age.astype(float)
        for par, (m, v), grad in ((self.enc, self.memenc, de), (self.dec, self.memdec, full)):
            shape = (B,) + (1,) * (par.ndim - 1)
            m *= 0.9
            m += 0.1 * grad
            v *= 0.99
            v += 0.01 * grad * grad
            par -= LR / s1.reshape(shape) * m / (np.sqrt(v / s2.reshape(shape)) + 1e-8)
        bounded = self.enc[2:4]
        bounded -= bounded.mean(-1, keepdims=True)
        scale = np.linalg.norm(bounded, axis=1).max(1)
        bounded /= np.maximum(1, scale / 4)[:, None, None]
        self.pending = None
        mode = np.bincount((3 * IDS[:, None] + code).ravel(), minlength=B * 3).reshape(B, 3).max(1)
        return observed, flags, confidence, mode


def simulate(seed, world, steps=STEPS, probe=None):
    scene = stimuli(seed, steps)
    w, p = rules(seed, world)
    if world == "disturb":
        mask = rng(seed, 8).integers(100, size=scene.masked.shape, dtype=np.int8) < 60
        scene.masked[SIZE : 2 * SIZE] = mask[SIZE : 2 * SIZE]
    if world == "independent":
        scene.masked[:] = True
    state = np.broadcast_to(scene.initial, (B, CELLS))
    agent = Adaptive(seed)
    log = np.empty((steps, len(TRACK), B), np.int64)
    for t in range(steps):
        b = int(SIZE <= t < 2 * SIZE)
        focus = scene.sample[t, 0]
        x = neighbors(state)
        options = agent.predict(x, focus)
        plan = choose(options, scene.goals[t], scene.preference[t])
        plan[1::2] = plan[0]
        sent = (plan + scene.offsets[t]) % 3
        pred = agent.commit(sent)
        _, clean = response(x, sent, p[b], w[b])
        y = np.where(scene.masked[t], scene.random[t], clean)
        if probe is not None:
            probe(t, agent, x, pred, sent, y)
        hits, flags, confidence, maximum = agent.learn(y)
        log[t, 0], log[t, 1], log[t, 2] = (
            hits,
            y[:, focus] == scene.goals[t],
            pred[:, focus] == y[:, focus],
        )
        log[t, 3:8] = flags
        log[t, 8], log[t, 9] = confidence, maximum
        state = y
        if t % 512 == 0 or t == steps - 1:
            assert (y[1::2] == y[0]).all()
            assert np.all(pred[:, focus] == options[IDS, sent])
            assert np.isfinite(agent.enc).all() and np.isfinite(agent.dec).all()
            assert all(len(v) <= BACKUP for v in agent.archive)
    assert np.array_equal(log[:, :, 0], log[:, :, 1])
    return log


def segments(seed, world, log):
    for phase in range(3):
        for begin, end in SLICES:
            values = log[phase * SIZE + begin : phase * SIZE + end].sum(0)
            for i in range(B):
                row = dict(
                    seed=seed,
                    world=world,
                    arm=ARMS[i // 2],
                    mode=("live", "matched")[i % 2],
                    phase=phase + 1,
                    begin=begin + 1,
                    end=end,
                    count=end - begin,
                )
                row.update(zip(TRACK, values[:, i]))
                if i % 2:
                    row["goal"] = ""
                yield row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--world", choices=WORLDS)
    args = p.parse_args()
    assert 0 <= args.shard < args.parts
    for kind in WORLDS if args.world is None else (args.world,):
        for s in SEEDS[args.shard :: args.parts]:
            write(args.out / "adapt" / kind / (str(s) + ".csv"), segments(s, kind, simulate(s, kind)))
            print(kind, s, flush=True)
