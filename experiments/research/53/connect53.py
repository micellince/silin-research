"""Causal readout from past numerical observations only."""

from world53 import CELLS, CHANNELS, EYE, PERMS, SHIFT, Future, np

A = np.arange(3)
S = np.arange(CHANNELS)
I4 = np.arange(4)
OUTPUTS = ("one", "two", "split", "table", "vote", "no_hint", "known")


def normalize(x):
    return x / x.sum(-1, keepdims=True)


def discover(x):
    # Fit every source and destination pairing from the first received observation.
    pairs = np.zeros((CHANNELS, CHANNELS, 3), int)
    ok = np.eye(CHANNELS, dtype=bool)
    for i in S:
        for j in S:
            counts = np.bincount(x[:, i] * 3 + x[:, j], minlength=9).reshape(3, 3)
            hits = counts[A, PERMS].sum(-1)
            ok[i, j] = hits.max() > 0.60 * len(x)
            pairs[i, j] = PERMS[hits.argmax()]
    for j in S:
        ok |= ok[:, j, None] & ok[None, j, :]
    groups = sorted(
        set(tuple(np.where(row)[0]) for row in ok if row.sum() >= 2), key=lambda u: (-len(u), u)
    )
    result = np.ones((2, CHANNELS), bool)
    for i, g in enumerate(groups[:2]):
        result[i] = False
        result[i, list(g)] = True
    return result, pairs, groups


class Forecast(Future):
    """Training features masked only in the two discovered branches."""

    def __init__(self, seed, first):
        super().__init__(seed, ("balance",) * 4)
        more = Future(seed + 1000000, ("balance",))
        for k in (1, 3):
            self.w.w[k] = more.w.w[0]
            self.d.w[k] = more.d.w[0]
            self.teacher[k] = more.teacher[0]
        self.groups, self.pairs, self.components = discover(first)
        self.mask = np.ones_like(self.w.w)
        self.mask[2:] = np.repeat(self.groups, 3, axis=1)[:, :, None]
        self.trim()

    def trim(self):
        self.w.w *= self.mask
        self.teacher *= self.mask
        self.w.m *= self.mask
        self.w.v *= self.mask

    def receive(self, x):
        super().receive(x, None)
        self.trim()


class Match:
    def __init__(self):
        self.init = np.full((CHANNELS, 6), 0.90 / (CHANNELS * 6))
        self.weights = self.init.copy()
        self.unknown = 0.10
        self.steps = 0

    def evaluate(self, sensor_forecast):
        # [branch, action, sensor, possible value] to a distribution over replies.
        label = EYE[PERMS]
        mapping = np.einsum("sk,kij->sij", self.weights, label)
        prob = np.einsum("basi,sij->baj", sensor_forecast, mapping)
        return 0.7 * prob + 0.1 * (1 - self.unknown) + self.unknown / 3

    def observe(self, sensors, y):
        self.weights *= np.where(PERMS[:, sensors].T == y, 0.8, 0.1)
        self.unknown /= 3
        norm = self.weights.sum() + self.unknown
        self.weights = self.weights / norm * 0.995 + 0.005 * self.init
        self.unknown = self.unknown / norm * 0.995 + 0.005 * 0.10
        self.steps += 1


def counts(x, y):
    k = np.arange(CHANNELS) * 9 + x * 3 + y
    return np.bincount(k.ravel(), minlength=CHANNELS * 9).reshape(CHANNELS, 3, 3)


class Reader:
    def __init__(self, model):
        self.model = model
        self.mapping = np.ones((4, 3, CHANNELS, 3))
        self.quality = np.zeros((4, CHANNELS))
        self.match = Match()
        self.table = np.ones((2, 3, CHANNELS, 3, 3))
        self.pending = None

    def fuse(self, source):
        voted = source.copy()
        for g in self.model.components:
            # Each component votes in the destination's own local symbols.
            if len(g) < 2:
                continue
            group = list(g)
            for j in g:
                converted = self.model.pairs[group, j][np.arange(len(g)), source[:, group]]
                hist = (converted[:, :, None] == A).sum(1)
                winners = hist.argmax(-1)
                ties = (hist == hist.max(-1, keepdims=True)).sum(-1) > 1
                voted[:, j] = np.where(ties, source[:, j], winners)
        return voted

    def propose(self, x, idx):
        if self.pending is not None:
            raise RuntimeError("missing feedback")
        enc, pred, _ = self.model.predict(x)
        q = normalize(self.mapping)
        heads = q[I4[:, None], pred[:, :, idx]]
        neural = [heads[0]]
        for h in (0, 2):
            ids = self.quality[h : h + 2].argmax(0) + h
            neural.append(heads[ids, :, S].transpose(1, 0, 2))
        source = x[SHIFT]
        alternatives = (source, self.fuse(source))
        simple = []
        for i, y in enumerate(alternatives):
            simple.append(normalize(self.table[i, :, S, y[idx]].transpose(1, 0, 2)))
        self.pending = (pred, alternatives, q)
        beliefs = np.stack(neural + simple)
        ans = self.match.evaluate(beliefs)
        # Without the scalar reply all symbol renamings are equiprobable.
        full = np.concatenate((ans, np.full((1, 3, 3), 1 / 3)))
        return full, beliefs[2], enc

    def commit(self, plan, r):
        if self.pending is None or len(self.pending) != 3:
            raise RuntimeError("no proposal")
        pred, x, q = self.pending
        self.model.commit(plan, r)
        self.pending = (pred[:, r], x, q, r)

    def receive(self, y, idx, signal):
        if self.pending is None or len(self.pending) != 4:
            raise RuntimeError("no execution")
        pred, x, q, r = self.pending
        self.pending = None
        self.model.receive(y)
        # Count all 12 channels but only one executed transition.
        by_code = (EYE[pred].transpose(0, 2, 1) @ EYE[y].reshape(CELLS, -1)).reshape(4, 3, CHANNELS, 3)
        before = q.argmax(-1)
        hit = by_code[I4[:, None, None], A[None, :, None], S, before].sum(1) / CELLS
        self.quality = 0.95 * self.quality + 0.05 * hit
        self.mapping = 0.98 * self.mapping + by_code
        for i, z in enumerate(x):
            self.table[i, r] += counts(z, y)
        self.match.observe(y[idx], signal)
