"""Six numeric learners. Input to learn() is just the executed key and one successor."""

import numpy as np

ARMS = ("last", "counts", "fixed", "blend", "bank", "shift")
SLOTS = 6
NOISE = np.array([0.015, 0.15, 0.36, 0.66] * 3)
CHANGE = np.repeat([0.005, 0.05, 0.25], 4)
EYE = np.eye(3)
M = len(ARMS)


class Learners:
    """Batched over worlds. No phase boundaries, desired goals, or clean data."""

    def __init__(self, start):
        self.start = start
        self.n = len(start)
        self.j = np.arange(self.n)
        self.latest = start.copy()
        self.freq = np.zeros((self.n, 9, 3))
        self.solo = np.full_like(self.freq, 1 / 3)
        # Three independent mixtures. Only the last two can recall snapshots.
        self.nmix = M - 3
        self.b = self.nmix * self.n
        self.bids = np.arange(self.b)
        self.belief = np.full((self.b, 9, len(NOISE), 3), 1 / 3)
        self.mass = np.full((self.b, len(NOISE)), 1 / len(NOISE))
        self.c = 2 * self.n
        self.ids = np.arange(self.c)
        self.members = np.zeros((self.c, SLOTS, 9), np.int8)
        self.size = np.zeros(self.c, np.int64)
        self.vote = np.zeros((self.c, SLOTS + 1))
        self.vote[:, 0] = 1.0
        self.recent = np.zeros((self.c, 9, 3), np.int64)
        self.buffer = np.zeros((96, self.c, 2), np.int64)
        self.steps = 0
        self.shifter = np.roll(np.arange(9).reshape(3, 3), -1, axis=1).reshape(-1)

    def probabilities(self):
        a = self.mass * (1 - NOISE)
        p = np.einsum("bh,bkhv->bkv", a, self.belief) + (self.mass @ NOISE)[:, None, None] / 3
        return p

    def estimates(self):
        # No argmax preference for the first symbol on an exact tie with the original guess.
        p = self.probabilities()
        mix = p[self.n :]
        q = np.clip(self.mass[self.n :] @ NOISE, 0.07, 0.6)
        votes = np.einsum("bh,bhkv->bkv", self.vote[:, 1:], EYE[self.members])
        combined = (
            mix * self.vote[:, 0, None, None]
            + votes * (1 - q[:, None, None])
            + (1 - self.vote[:, 0, None, None]) * q[:, None, None] / 3
        )
        return np.concatenate((self.freq, self.solo, p[: self.n], combined))

    def predict(self):
        out = self.estimates()
        start = np.broadcast_to(self.start, (M - 1, self.n, 9)).reshape(-1, 9)
        mx = out.max(-1)
        code = np.where(
            np.take_along_axis(out, start[..., None], 2)[..., 0] == mx, start, out.argmax(-1)
        )
        return np.concatenate((self.latest[None], code.reshape(M - 1, self.n, 9)))

    def save(self):
        winners = self.recent.max(2)
        good = (winners.min(1) >= 2) & (winners.sum(1) >= 0.70 * len(self.buffer))
        hard = self.recent.argmax(2)
        hard[self.n :] = hard[self.n :, self.shifter]
        present = np.arange(SLOTS)[None] < self.size[:, None]
        equal = (self.members == hard[:, None, :]).all(2) & present
        # FIFO over last six distinct discoveries. Repeats do not reset any weights.
        selected = good & ~equal.any(1)
        loc = np.where(selected)[0]
        if len(loc):
            self.members[loc, 1:] = self.members[loc, :-1]
            self.members[loc, 0] = hard[loc]
            self.vote[loc, 0] += self.vote[loc, -1]
            self.vote[loc, 2:] = self.vote[loc, 1:-1]
            self.vote[loc, 1] = 0.0
            self.size[loc] = np.minimum(SLOTS, self.size[loc] + 1)
        return selected

    def learn(self, key, outcome):
        # Scalar controls
        self.latest[self.j, key[0]] = outcome[0]
        self.freq[self.j, key[1]] = 0.8 * self.freq[self.j, key[1]] + EYE[outcome[1]]
        p = self.solo[self.j, key[2]] * (0.08 + 0.76 * EYE[outcome[2]])
        self.solo[self.j, key[2]] = 0.97 * p / p.sum(1, keepdims=True) + 0.01
        # Estimate a distribution for the *next encounter* with the observed key.
        k, y = key[3:].reshape(-1), outcome[3:].reshape(-1)
        before = self.belief[self.bids, k]
        z = before * (NOISE[None, :, None] / 3 + (1 - NOISE)[None, :, None] * EYE[y][:, None, :])
        evidence = z.sum(2)
        self.belief[self.bids, k] = (1 - CHANGE)[None, :, None] * z / evidence[:, :, None] + CHANGE[
            None, :, None
        ] / 3
        joint = self.mass * evidence
        prob = joint.sum(1)
        q = np.clip(self.mass[self.n :] @ NOISE, 0.07, 0.6)
        self.mass = 0.998 * joint / prob[:, None] + 0.002 / len(NOISE)
        # Rate old predictions with the PRE-arrival likelihood only.
        k, y = k[self.n :], y[self.n :]
        agree = self.members[self.ids, :, k] == y[:, None]
        self.vote[:, 0] *= prob[self.n :]
        self.vote[:, 1:] *= q[:, None] / 3 + (1 - q[:, None]) * agree
        self.vote /= self.vote.sum(1, keepdims=True)
        pos = self.steps % len(self.buffer)
        if self.steps >= len(self.buffer):
            ko, yo = self.buffer[pos].T
            self.recent[self.ids, ko, yo] -= 1
        self.buffer[pos, :, 0], self.buffer[pos, :, 1] = k, y
        self.recent[self.ids, k, y] += 1
        self.steps += 1
        added = (
            self.save() if self.steps >= 96 and self.steps % 32 == 0 else np.zeros(self.c, dtype=bool)
        )
        self.vote *= 0.984
        self.vote[:, 0] += 0.016 * np.where(self.size == 0, 1.0, 0.6)
        self.vote[:, 1:] += (
            0.0064
            * (np.arange(SLOTS)[None, :] < self.size[:, None])
            / np.maximum(self.size[:, None], 1)
        )
        return added.reshape(2, self.n)

    def verify(self):
        for a in (self.mass, self.vote, self.belief, self.solo, self.probabilities()):
            assert np.isfinite(a).all() and a.min() >= 0
            np.testing.assert_allclose(a.sum(-1), 1.0, rtol=1e-10, atol=1e-12)
        assert (self.recent >= 0).all() and (self.recent.sum((1, 2)) == min(self.steps, 96)).all()
        assert not self.vote[:, 1:][np.arange(SLOTS)[None, :] >= self.size[:, None]].any()
