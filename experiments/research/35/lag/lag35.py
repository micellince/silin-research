"""A fixed one- or two-reply context, independent of the real accumulator."""
from pathlib import Path
import sys
import argparse
from time import monotonic
import hashlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mixed35 import (Bank, SEEDS, TARGET, np, t, OPEN, FILL_Q, FILL_A, cues,
                     design, encoded, normalize, save_ev)
from overlap35 import Regularized, make, DEFAULT_RIDGE
from network35 import Prediction, tri

SOURCES = ('half', 'last', 'split', 'pool')
RIDGES = {'fine': .01, 'rls': DEFAULT_RIDGE}
TAGS = tuple(f'{r}_{s}' for r in RIDGES for s in SOURCES)
MODES = ('continuous', 'continuous_gap')
FORMS = dict(end=(0, 0), cue_near=(1, 0), cue_casual=(2, 0),
             q_near=(0, 60), q_casual=(0, 120), both_casual=(2, 120))
CASES = {('gap_' if n else '')+name: (n, cue, shift, False)
         for n in (0, 1) for name, (cue, shift) in FORMS.items()}
CASES.update(two_gaps=(2, 0, 0, False), cold=(0, 0, 0, True))
WEIGHTS = ('weights', 'decoder', 'P')


class Lag(Regularized):
    """Only the context source changes. Inherited observe() still updates W, D, P and m."""
    def __init__(self, circuit, batch, ridge, source):
        super().__init__(circuit, batch, ridge)
        assert source in ('last', 'split', 'pool') and circuit.spec.context == 512
        self.source = source
        self.trace = t.zeros(batch, 1 if source == 'last' else 2, 256, dtype=t.int8)
        # The circuit permutes coordinates before reading them. Select the
        # second half in that same output order, not in latent index order.
        self.older = t.zeros(1024, dtype=t.bool)
        self.older[circuit.context_source[768:]] = True

    def context(self):
        latest = self.trace[:, :1].float()
        if self.source == 'last':
            return self.c.expand(latest)
        earlier = self.trace[:, 1:2].float()
        if self.source == 'pool':
            return self.c.expand(latest + earlier)
        return t.where(self.older, self.c.expand(earlier), self.c.expand(latest))

    @t.no_grad()
    def predict(self, x, *, cold=False):
        self._check(x)
        c = self.c
        m = t.zeros_like(self.m) if cold else self.m
        prev = tri(m, c.theta)
        key = c.bind(x, t.zeros_like(prev) if cold else self.context())
        p = normalize(key) @ self.weights
        # Identical accumulator and projected actual-state forecast to Dual.predict.
        offset = c.decay*m + c.gain*(.32*x + .14*c.mix(prev) + c.bias)
        latent = offset + c.gain*c.expand(c.code(p))
        return Prediction(key, offset, p, latent, tri(latent, c.theta))

    @t.no_grad()
    def observe(self, x, y, *, learn=True):
        result = super().observe(x, y, learn=learn)
        # Never write the prediction. The observed reply alone advances history.
        received = self.c.content(y).to(t.int8)
        self.trace = t.cat((received, self.trace[:, :-1]), 1)
        return result

    def clone(self):
        obj = Lag(self.c, self.batch, self.ridge, self.source)
        obj.turn = self.turn
        for k in (*WEIGHTS, 'm', 'trace'):
            setattr(obj, k, getattr(self, k).clone())
        return obj

    def save(self, path):
        raise NotImplementedError('Experiment uses explicit snapshots, never the trace-free parent format')


def build(tag, seed):
    family, source = tag.split('_')
    base = make(f'{family}_half', seed, batch=4)
    assert base.ridge == RIDGES[family]
    return base if source == 'half' else Lag(base.c, 4, base.ridge, source)


def digest_tensor(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def checkpoint(net):
    trace = net.trace.clone() if isinstance(net, Lag) else None
    return net.turn, net.m.clone(), trace


def restore(net, state):
    turn, m, trace = state
    net.turn = turn
    net.m = m.clone()
    if trace is not None:
        net.trace = trace.clone()


@t.no_grad()
def train(tag, seed, z, mode, *, net=None, fillers=None):
    rows = design(seed)[0]
    if net is None:
        net = build(tag, seed)
    trajectory = hashlib.sha256()

    def commit(q, y):
        net.observe(z[q].expand(4, 1, -1), z[y].expand(4, 1, -1))
        trajectory.update(net.m.contiguous().numpy().tobytes())

    for turn, (q, marker, answer) in enumerate(rows.transpose(1, 2, 0)):
        commit(OPEN, cues(0, 0)[marker, None])
        if mode == 'continuous_gap':
            if fillers is None:
                commit(FILL_Q, FILL_A)
            else:
                commit(*fillers[turn])
        commit(q[:, None], 220 + answer[:, None])
    assert net.turn == (240 if mode == 'continuous_gap' else 160)
    return net, trajectory.hexdigest()


@t.no_grad()
def probe(net, z, perm, reverse=False, *, extra=None):
    cases = dict(CASES)
    selected = {}
    if extra is not None:
        cases.update({case: (1, 0, 0, False) for case in extra})
    end = checkpoint(net)
    before = {key: digest_tensor(getattr(net, key)) for key in WEIGHTS}
    trials = [(case, marker) for case in cases for marker in (0, 1)]
    if reverse:
        trials.reverse()
    records = {}
    contents = None
    for case, marker in trials:
        restore(net, end)
        gap, form, shift, cold = cases[case]
        def push(x, y):
            net.observe(z[x].expand(4, 1, -1), z[y].expand(4, 1, -1), learn=False)

        push(OPEN, int(cues(0, form)[marker]))
        for _ in range(gap):
            if extra is not None and case in extra:
                push(*extra[case])
            else:
                push(FILL_Q, FILL_A)
        if extra is not None:
            selected[case, marker] = (net.source_index().numpy() if hasattr(net, 'source_index')
                                      else np.full(4, -1))
        q = z[TARGET + shift].expand(4, -1, -1)
        prior = net.predict(q, cold=cold)
        if contents is None:
            contents = net.c.content(z[220+perm])
        result = net.decode(prior, contents)
        # Keep true candidate indices confined to the evaluator.
        idx = result.scores.argmax(-1).numpy()
        records[case, marker] = (
            np.where(result.margin.numpy() > 1e-6, perm[idx], -1).astype('i2'),
            result.choice.numpy() != -1, result.top.numpy(), result.margin.numpy(),
            result.A.to(t.int8), result.B.to(t.int8))
        assert net.turn == end[0] + gap + 1
    restore(net, end)
    assert net.turn == end[0] and t.equal(net.m, end[1])
    if end[2] is not None:
        assert t.equal(net.trace, end[2])
    for key in WEIGHTS:
        assert digest_tensor(getattr(net, key)) == before[key]

    output = {}
    for j, name in enumerate(('ix', 'accept', 'top', 'margin')):
        output[name] = np.stack([np.stack([records[c, b][j] for b in (0, 1)], 1)
                                 for c in cases]).reshape(len(cases), 2, 2, 2, 40)
    output['change'] = np.stack([
        np.stack([(records[c, 0][j] != records[c, 1][j]).sum(-1).numpy()
                  for j in (4, 5)], -1) for c in cases
    ]).reshape(len(cases), 2, 2, 40, 2).astype('u2')
    output['pred_hash'] = np.asarray([[[digest_tensor(records[c, b][j]) for j in (4, 5)]
                                       for b in (0, 1)] for c in cases], dtype='S64')
    output['weights_hash'] = np.asarray([before[k] for k in WEIGHTS], dtype='S64')
    if extra is not None:
        output['selected'] = np.stack([np.stack([selected[c,b] for b in (0,1)])
                                       for c in cases]).astype('i1')
    return output


def run(out):
    start = monotonic()
    out.mkdir(exist_ok=True, parents=True)
    bank = encoded(Bank())
    reference = {}
    for tag in TAGS:
        results = []
        for mode in MODES:
            for s in SEEDS:
                z = bank[s]
                net, trajectory = train(tag, s, z, mode)
                perm = design(s)[-1]
                evidence = probe(net, z, perm)
                if s == SEEDS[0]:
                    replay = probe(net, z, perm, reverse=True)
                    assert all(np.array_equal(evidence[k], replay[k]) for k in evidence)
                same = trajectory, digest_tensor(net.decoder)
                assert reference.setdefault((mode, s), same) == same
                evidence['m_hash'] = np.asarray(trajectory, dtype='S64')
                results.append(evidence)
        traces = {k: np.stack([r[k] for r in results]).reshape(len(MODES), len(SEEDS), *results[0][k].shape)
                  for k in results[0]}
        traces.update(cases=np.array(tuple(CASES)), modes=np.array(MODES), seeds=np.array(SEEDS))
        save_ev(out, tag, traces)
        print(tag, round(monotonic()-start, 1), 's', flush=True)


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE)
    run(parser.parse_args().out)
