"""Long-log adaptation of the sealed 92-turn Continuing experiment.

The lab's original sleep/replay modules are part of a pre-scored source seal.
Recompute the same sufficient statistics in the *same order* as commit, then
use the original split, readout and learning code. No larger error tolerance.
"""
from continuing35 import Continuing
from individual35 import DifferenceHead
from network35 import normalize, t, tri
from sleep35 import LocalReference


@t.no_grad()
def ordered_replay(person, observations):
    """Validate the short-time trace and online C statistics, in float32.

    This is a numerical consistency test, not authentication of the writer.
    The manifest separately checks the state and event files as bytes.
    """
    if not person.turn or len(observations) != person.turn:
        raise ValueError('A complete observed trajectory is required')
    c = person.net.c
    m = t.zeros_like(person.net.m)
    reference = DifferenceHead()
    keys = t.empty(person.turn, 1024)
    replies = t.empty(person.turn, 256)
    for i, (q, y) in enumerate(observations):
        x = person._prepare(q, True)
        r = c.content(person._prepare(y, True))
        prev = tri(m, c.theta)
        k = normalize(c.bind(x, prev))
        offset = c.decay*m + c.gain*(.32*x + .14*c.mix(prev) + c.bias)
        m = offset + c.gain*c.expand(r)
        reference.observe(k, r)
        keys[i] = k[0, 0]
        replies[i] = r[0, 0]
    if not t.equal(m, person.net.m) or any(
        not t.equal(getattr(reference, name), getattr(person.relative, name))
        for name in ('mu', 'center', 'cov')
    ):
        raise ValueError('History disagrees with this subject')
    return keys, replies


class Replayable(Continuing):
    """Continue learning with the same split as Continuing, even on long logs."""

    def sleep(self, events):
        p = self.person
        split, aux = LocalReference._fit(p, *ordered_replay(p, events))
        if not split.active:
            self._clear()
            return False
        right, origin_r, targets = aux
        self.readouts = dict(
            left=split.axis, right=right, origin_r=origin_r,
            origin_k=p.relative.mu[0, 0].clone(),
            counts=t.tensor(split.counts, dtype=t.long),
            means=split.means, scatter=split.scatter, targets=targets,
        )
        self.prepared = p.turn
        return True
