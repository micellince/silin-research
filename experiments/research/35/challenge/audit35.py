"""Blind NumPy replay of Silin 35 and a within-pair identity control."""
import argparse, hashlib, json, os, sys
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (19, 71, 233, 509, 997)
PAIRS = np.arange(60).reshape(10, 6)[:, 1:5].reshape(20, 2)
I = np.arange(20)
WORLDS = np.column_stack((I*0, I+1, I+21, I+41))


def history(seed, generator=None):
    """Build question/reply permutations separately. Never read targets from scores."""
    orientation = np.random.default_rng(34000 + seed).permutation(np.arange(20)//5)
    stream = np.broadcast_to(np.arange(60)[None, :, None], (61, 60, 2)).copy()
    for pair, flags in zip(PAIRS, orientation):
        stream[:, pair, 0] = pair[::-1] if flags & 2 else pair
        stream[:, pair, 1] = pair[::-1] if flags in (1, 2) else pair
    for pair, (_, bind, order, both) in zip(PAIRS, WORLDS):
        stream[bind, pair, 1] = stream[0, pair[::-1], 1]
        stream[order, pair] = stream[0, pair[::-1]]
        stream[both, pair, 0] = stream[0, pair[::-1], 0]
    assert (np.sort(stream, axis=1) == np.arange(60)[:, None]).all()
    assert np.unique(stream.reshape(61, -1), axis=0).shape[0] == 61
    gold = np.empty((61, 60), int)
    for w, rows in enumerate(stream):
        gold[w, rows[:, 0]] = rows[:, 1]
        if w:
            pair = PAIRS[(w-1) % 20]
            changed = (rows != stream[0]).any(1)
            assert np.array_equal(np.flatnonzero(changed), pair)
            different = np.flatnonzero(gold[w] != gold[0])
            assert np.array_equal(different, [] if 21 <= w <= 40 else pair)
    if generator:
        actual, labels = generator(seed)
        assert np.array_equal(actual, stream) and np.array_equal(labels, gold)
    return gold


def decode(bits):
    neg, pos = bits
    assert bits.dtype == np.uint8 and not (neg & pos).any()
    return np.unpackbits(pos, axis=-1).astype('i1') - np.unpackbits(neg, axis=-1).astype('i1')


def control(credit, picks, truth, accepted):
    """Axes of picks: seed, edited pair, query slot, world (base, R, QR, Q)."""
    out = {}
    for name, slots in [('normal', [0,1]), ('swapped', [1,0]), ('first', [0,0]), ('second', [1,1])]:
        good = picks[:, :, slots] == truth
        both = good[..., :2].all(-1)
        quartet = both.all(-1)
        out[name] = dict(
            local=float(credit[:, :, slots, 0].mean()),
            both=float(both.mean()),
            both_accepted=float((both & accepted[:, :, slots, :2].all(-1)).mean()),
            quartet=float(quartet.mean()), eight=float(good.all((-1,-2)).mean()),
            reverse_both=float(good[..., 2:].all(-1).mean()))
    out['collapsed'] = {k:(out['first'][k]+out['second'][k])/2 for k in out['normal']}
    for k in ('swapped','collapsed'):
        assert np.isclose(out[k]['local'], out['normal']['local'])
    assert out['collapsed']['quartet'] == 0
    assert np.isclose(out['collapsed']['both'], (out['normal']['both']+out['swapped']['both'])/2)
    return out


def audit(path, offset=120):
    """Read the original trace only. Optional arrays provide additional integrity checks."""
    assert __debug__ and offset in (0,60,120)
    with np.load(path, allow_pickle=False) as z:
        if 'seeds' in z: assert tuple(z['seeds']) == SEEDS
        if 'surprise' in z:
            e = z['surprise']
            for w in range(1, 61):
                start = PAIRS[(w-1)%20, 0]
                assert np.array_equal(e[:, 0, :start], e[:, w, :start])
        # Read just the target questions before unpacking ternary values.
        bits = z['A'].take((offset+PAIRS).ravel(), axis=3)
        assert bits.shape[:4] == (2,5,61,40)
        width = 8*bits.shape[-1]
        if 'spec' in z: assert json.loads(z['spec'].item()).get('width',width) == width
        scores = z['scores']
        assert scores.shape == (5,61,220,60) and np.isfinite(scores).all()
        focused = scores[:, WORLDS[:, None, :], offset+PAIRS[:, :, None]]
        if 'Q' in z and 'key' in z:
            q = decode(z['Q'][:, :, :, offset:offset+60])[:, :, PAIRS.ravel()]
            for s, key in enumerate(z['key']):
                def unit(x):
                    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
                recovered = unit(q[s].astype(float)) @ unit(key.astype(float)).T
                assert np.allclose(recovered, scores[s][:, offset+PAIRS.ravel()], rtol=0, atol=2e-6)
    # Count edited coordinates directly. Include sign reversals exactly once.
    del scores
    delta = np.empty((5,20,2,2,20), dtype=np.int32)
    for s in range(5):
        a = decode(bits[:, s]).reshape(61,20,2,width)
        for i, (l,r,u,v) in enumerate(WORLDS):
            delta[s,:,:,0,i] = np.count_nonzero(a[l] != a[r], axis=-1)
            delta[s,:,:,1,i] = np.count_nonzero(a[u] != a[v], axis=-1)
    maxima = delta == delta.max(-1, keepdims=True)
    own = np.eye(20, dtype=bool)[None, :, None, None, :]
    near = own[..., I^1]
    credit = (maxima & own).sum(-1)/maxima.sum(-1)
    target = (delta * own).sum(-1)[..., 0]
    other = (delta * near).sum(-1)[..., 0]
    assert np.issubdtype(target.dtype, np.signedinteger)
    win = focused.argmax(-1)
    gap = np.diff(np.sort(focused, axis=-1)[..., -2:], axis=-1)[..., 0]
    picks = np.where(gap > 1e-6, win, -1)
    accepted = (gap >= .08) & (focused.max(-1) >= .32)
    truth = np.stack([history(s)[WORLDS[:, None, :], PAIRS[:, :, None]] for s in SEEDS])
    correct = picks == truth
    success = np.argwhere(correct.all((-1,-2)))
    return dict(
        width=width, target=float(target.mean()/width), near=float(other.mean()/width),
        advantage=float((target-other).mean()/width), reverse=float(credit[...,1].mean()),
        local_seeds=credit[...,0].mean((1,2)).tolist(),
        both_seeds=correct[...,:2].all(-1).mean((1,2)).tolist(),
        local_ties=int((maxima[...,0,:].sum(-1)>1).sum()),
        choice_ties=int((picks[...,:2] < 0).sum()),
        eight_cases=[[SEEDS[s],int(i)] for s,i in success],
        **control(credit, picks, truth, accepted))


def compare(record, report, offset):
    name = {0:'original', 60:'near', 120:'casual'}[offset]
    a, c = report['A'][name], report['choice'][name]
    for key in ('target','near','advantage','reverse'):
        np.testing.assert_allclose(record[key], a[key], rtol=0, atol=1e-12)
    np.testing.assert_allclose(record['normal']['local'], a['local'])
    np.testing.assert_allclose(record['local_seeds'], a['seeds'][0])
    np.testing.assert_allclose(record['both_seeds'], c['default']['both_seeds'])
    for key in ('both','both_accepted','quartet'):
        np.testing.assert_allclose(record['normal'][key], c['default'][key])
    np.testing.assert_allclose(record['normal']['reverse_both'], c['reverse']['both'])


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('paths', nargs='*', type=Path)
    cli.add_argument('--offset', type=int, choices=(0,60,120), default=120)
    cli.add_argument('--generator', action='store_true', help='Also verify the source generator, which imports Torch')
    cli.add_argument('--report', type=Path, help='Optional reference JSON, compared after independent scoring')
    args = cli.parse_args()
    paths = args.paths or [ROOT/'results'/f'{tag}.npz' for tag in ('main','wide')]
    result = {p.stem:audit(p,args.offset) for p in paths}
    if args.generator:
        lock = json.loads((ROOT/'results/inputs.json').read_text())['files']
        for filename in ('corpus35.py','run35.py','probes.tsv','frozen.npz'):
            assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest() == lock['35/'+filename]
        sys.path.insert(0,str(ROOT))
        from corpus35 import histories
        for seed in SEEDS: history(seed, histories)
    if args.report:
        ref = json.loads(args.report.read_text())
        for name, rec in result.items(): compare(rec, ref[name], args.offset)
    print(json.dumps(result, indent=2, allow_nan=False))
