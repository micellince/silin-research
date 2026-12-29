"""Shared Continuing stream, contrasting two local centered statistics."""
from pathlib import Path
from copy import deepcopy
import sys
import argparse
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stream35 import Continuing, replay, material, margin, SEEDS, t, np, normalize, save_ev
from corpus35 import TARGET, pack, tri

HALF_LIFE = 32
RATE = 2 ** (-1 / HALF_LIFE)
PATHS = ('same', 'flip', 'pulse')
STEPS = (0, 4, 8, 12, 16, 24, 32, 48, 64)
METHODS = ('cumulative', 'decay32')
ANCHORS = ('origin_k', 'origin_r', 'left', 'right')


class DecayingLocal:
    """Read the shared individual, but never write into it or its original local maps."""
    def __init__(self, control):
        assert control.active and control.prepared == control.turn == 92
        self.base = control
        view = object.__new__(Continuing)
        view.person = control.person
        view.prepared = control.prepared
        view.readouts = {k: v if k in ANCHORS else v.clone() for k,v in control.readouts.items()}
        self.view = view
        self.mass = view.readouts['counts'].double()

    def observe(self, key, content):
        h = self.view.readouts
        # Same observation-based split as Continuing.commit. No labels here.
        i = int((content.double()-h['origin_r']) @ h['right'] > 0)
        h['counts'][i] += 1
        self.mass.mul_(RATE)
        h['scatter'].mul_(RATE)
        self.mass[i] += 1
        total = float(self.mass[i])
        left = key - h['means'][i]
        h['means'][i].add_(left / total)
        h['targets'][i].add_((content - h['targets'][i]) / total)
        h['scatter'][i].addcmul_(left[:, None], (content - h['targets'][i])[None, :])

    def forecasts(self, q):
        assert self.view.person is self.base.person
        for k in ANCHORS:
            assert self.view.readouts[k] is self.base.readouts[k]
        a, b = self.base.forecast(q), self.view.forecast(q)
        assert t.equal(a.whole, b.whole) and t.equal(a.contribution, b.contribution)
        return a.contribution, t.stack([a.displacement, b.displacement])


def batch_check(head, keys, replies, n):
    """Offline float64 reference. All 92 starting records equally weighted initially."""
    assert len(keys) == len(replies) == 92+n
    k, r = keys.double(), replies.double()
    h0 = head.base.readouts
    groups = ((r-h0['origin_r']) @ h0['right'] > 0).long()
    counts = t.bincount(groups, minlength=2)
    assert t.equal(h0['counts'], counts) and t.equal(head.view.readouts['counts'], counts)
    age = t.arange(91+n, -1, -1, dtype=t.float64).clamp_max(n)
    errors = np.zeros((2, 4))
    for j, h in enumerate((h0, head.view.readouts)):
        w = t.ones_like(age) if j == 0 else t.exp2(-age/HALF_LIFE)
        mass = counts if j == 0 else head.mass
        for i in (0,1):
            keep = groups == i
            x, y, weight = k[keep], r[keep], w[keep, None]
            den = weight.sum()
            xbar = (weight*x).sum(0)/den
            ybar = (weight*y).sum(0)/den
            cross = (x - xbar).T @ (weight * (y - ybar))
            errs = [abs(float(den-mass[i])), float((xbar-h['means'][i]).abs().max()),
                    float((ybar-h['targets'][i]).abs().max()),
                    float((cross-h['scatter'][i]).abs().max())]
            errors[j] = np.maximum(errors[j], errs)
    assert (errors < [1e-10, 2e-6, 3e-6, 5e-5]).all(), errors
    return errors


@t.no_grad()
def one(seed, code, sequence, train, questions, answer_forms):
    start = Continuing(seed)
    log = [(code[x], code[y]) for x, y in sequence]
    for q, y in log:
        start.commit(q, y)
    assert start.sleep(log)
    anchors = {k: start.readouts[k].clone() for k in ANCHORS}
    head_k, head_r = replay(start.person, log)
    perm = np.random.default_rng(35219 + seed).permutation(60)
    ask = code[questions]
    facts = code[120 + TARGET]
    records = []
    for path in PATHS:
        control = deepcopy(start)
        local = DecayingLocal(control)
        p = control.person
        c = p.net.c
        xs, ys = list(head_k), list(head_r)
        history = list(log)
        for n in range(65):
            if n:
                j, reply_id = train[(n-1) % 32]
                alternate = (path == 'flip') or (path == 'pulse' and n <= 8)
                event = code[int(j)], code[int(reply_id) ^ int(alternate)]
                # Compute the same pre-observation key as the parent model.
                key = normalize(c.bind(p._prepare(event[0], True), tri(p.net.m, c.theta)))[0, 0]
                v = c.content(p._prepare(event[1], True))[0, 0]
                control.commit(*event)
                local.observe(key, v)
                history.append(event)
                xs.append(key)
                ys.append(v)
            if n not in STEPS:
                continue
            before = control.turn
            _, signals = local.forecasts(ask)
            fact_b, fact_c = local.forecasts(facts)
            assert before == control.turn == 92+n
            if n == 0:
                assert t.equal(signals[0], signals[1]) and t.equal(fact_c[0], fact_c[1])
                origin = fact_c[0].clone()
            # All predictions are now fixed. Only evaluation gets held-out wordings.
            reference = normalize(p.reply_codes(code[answer_forms]))
            scores = np.stack([margin(s, reference) for s in signals])
            candidates = p.reply_codes(code[220+perm])
            decision = p.match(fact_b, candidates)
            chosen = np.where(decision.margin.numpy() > 1e-6,
                              perm[decision.scores.argmax(-1).numpy()], -1)
            batch = batch_check(local, t.stack(xs), t.stack(ys), n)
            records.append(dict(margin=scores, C=signals.to(t.int8).numpy(),
                                fact_change=(fact_c != origin).sum((1,2)).numpy().astype('u2'),
                                fact_between=np.uint16((fact_c[0] != fact_c[1]).sum().item()),
                                fact_choice=chosen.astype('i2'), fact_gate=(decision.choice >= 0).numpy(),
                                mass=local.mass.numpy().copy(), batch=batch))
        # Verify the observation stream independently of the incremental cache.
        k, r = replay(p, history)
        assert t.equal(k, t.stack(xs)) and t.equal(r, t.stack(ys))
        assert all(t.equal(control.readouts[name], anchors[name]) for name in ANCHORS)
    return {k: np.stack([a[k] for a in records]).reshape(len(PATHS), len(STEPS), *v.shape)
            for k,v in records[0].items()}


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    results, truths = [], []
    for seed in SEEDS:
        for fold in range(3):
            code, streams, tests, forms, _, truth = material(seed, fold)
            truths.append(truth[:, TARGET])
            for j in range(4):
                results.append(one(seed, code, streams['interleaved'][j], streams['habit'][j], tests, forms))
        print(seed, round(monotonic()-start, 2), 's', flush=True)
    ev = {k: np.stack([r[k] for r in results]).reshape(5, 3, 2, 2, *v.shape)
          for k,v in results[0].items()}
    # Preserve only one packed copy of a repeated ternary row.
    c = ev.pop('C')
    packed = pack(c.reshape(-1, 256)).transpose(1, 0, 2).reshape(-1, 64)
    unique, inverse = np.unique(packed, axis=0, return_inverse=True)
    ev.update(C=unique, row=inverse.reshape(c.shape[:-1]).astype('u4'),
              truth=np.stack(truths).reshape(5, 3, 2, 40).astype('i2'),
              seeds=np.array(SEEDS), paths=np.array(PATHS), steps=np.array(STEPS),
              methods=np.array(METHODS), half_life=np.array(HALF_LIFE))
    save_ev(out, 'evidence', ev)
    print('saved', (out/'evidence.npz').stat().st_size, 'bytes', flush=True)


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE)
    run(parser.parse_args().out)
