"""Orion. One trajectory per assigned history, with four simultaneous A forecasts."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from confidence35 import Novel, Fresh
from forecast35 import Individual, assess, material
from corpus35 import SEEDS, TARGET, OUT, np, t, tri, pack


def settings(circuit):
    lam = circuit.decay
    values, counts = lam.unique(sorted=True, return_counts=True)
    assert t.equal(values, t.tensor([.20, .50, .80, .94]))
    assert counts.tolist() == [256] * 4
    index = np.stack([np.flatnonzero(lam.numpy() == v) for v in values.numpy()])
    factors = t.stack((t.zeros_like(lam), t.ones_like(lam),
                       t.full_like(lam, .5466), 1. - lam.square()))
    assert abs(float(factors[3].double().mean()) - .5466) < 1e-7
    return factors, index


def forecast(net, x, factors):
    # All arms receive the same pre-state and code. Neither question type
    # nor any answer, reference score or candidate catalog enters this step.
    c = net.c
    p = net.predict(x[None])
    b = c.code(p.drive[0])
    contribution = c.gain * c.expand(b)
    a = tri(p.offset[0, :, None] + factors * contribution[:, None], c.theta)
    assert t.equal(p.A[0], a[:, 1])
    assert t.equal(tri(p.offset[0], c.theta), a[:, 0])
    return p.offset[0], a, b


@t.no_grad()
def trajectory(seed, code, story, truth, old, row):
    person = Individual(seed)
    factors, index = settings(person.net.c)
    records = []
    for q, r in story:
        x = code[q:q+1]
        h, a, b = forecast(person.net, x, factors)
        y = code[r:r+1]
        gold, reply = assess(person, h, y)
        updated = person.commit(x, y)
        assert t.equal(updated['actual'][0], gold)
        assert t.equal(updated['forecast'][0], a[:, 1])
        records.append((a, b, gold, reply))

    frozen = {k: v.clone() for k, v in person._state().items()}
    for i in range(3):
        h, a, b = forecast(person.net, code[TARGET + 60*i], factors)
        gold, reply = assess(person, h, code[220 + truth[TARGET]])
        records.append((a, b, gold, reply))
    _, u, _ = forecast(person.net, code[180:220], factors)
    assert person.turn == 92 and all(t.equal(frozen[k], v) for k, v in person._state().items())

    a, b, gold, reply = (t.cat(items).numpy() for items in zip(*records))
    phase = np.r_[(story[:, 0] >= 280).astype('u1'), np.repeat([2, 3, 4], 40)]
    # On bank 1 compare both sign bits directly, including known, full,
    # the true state, B and the realized reply code, without unpacking.
    if old is not None:
        assert np.array_equal(phase, old['phase'][row])
        paired = np.concatenate((a[:, :2], gold[:, None]), axis=1)
        assert np.array_equal(pack(paired), old['state'][:, row][:, :, (0, 3, 4)])
        assert np.array_equal(pack(np.stack((b, reply), axis=1)), old['content'][:, row][:, :, (3, 4)])
        assert np.array_equal(pack(u[:, :2].numpy()), old['unknown'][:, row][:, :, (0, 3)])

    def grouped(mask):
        # Per query x retention group x arm, in exact integer counts.
        return np.take(mask, index, axis=-1).sum(-1, dtype='u2').transpose(0, 2, 1)

    error = a != gold[:, None]
    return dict(error=grouped(error), damage=grouped(error & ~error[:, :1]),
                changed=grouped((u != u[:, :1]).numpy()), phase=phase)


def build(split):
    assert SEEDS == (19, 71, 233, 509, 997) and t.get_num_threads() == 1
    old = bank = None
    if split == 'first':
        with np.load(OUT/'forecast/evidence.npz', allow_pickle=False) as z:
            old = {k: z[k] for k in ('state', 'content', 'phase', 'unknown')}
    else:
        bank = {'second': Fresh, 'third': Novel}[split]()
    results = []
    for seed in SEEDS:
        for fold in range(3):
            code, streams, _, _, _, truth = material(seed, fold)
            if bank is not None:
                code[:280] = bank.project(seed, 1024, True)
            for world, story in enumerate(streams['interleaved']):
                results.append(trajectory(seed, code, story, truth[world % 2], old, len(results)))
        print(split, 'complete through seed', seed, flush=True)
    return {key: np.stack([x[key] for x in results]) for key in results[0]}
