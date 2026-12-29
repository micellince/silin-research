"""Orion. Run the locked prediction comparison or audit just the archived counts."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPLITS = ('first', 'second', 'third')
PHASES = ('incoming_fact', 'incoming_habit', 'exact', 'near', 'casual', 'near_unknown', 'far_unknown')
N = (60, 32, 40, 40, 40, 20, 20)
GROUPS = ('0.20', '0.50', '0.80', '0.94', 'all')
ARMS = ('known', 'full', 'fixed', 'clock')
FIELDS = ('error', 'damage', 'changed')


def seals():
    for path in (HERE/'plan.sha256', HERE/'source.sha256', ROOT/'confidence-plan.sha256',
                 ROOT/'confidence-source.sha256', ROOT/'confidence-third.sha256'):
        for line in path.read_text().splitlines():
            expected, name = line.split('  ', 1)
            assert hashlib.sha256((path.parent/name).read_bytes()).hexdigest() == expected, name


def aggregate(z):
    """Retain each seed x fold x history, group by phase and keep all four arms."""
    ids = z['phase']
    assert ids.shape == (60, 212) and (ids[:, :92] < 2).all()
    assert np.all(ids[:, 92:] == np.repeat([2, 3, 4], 40))
    for j, n in enumerate(N[:5]):
        assert np.all((ids == j).sum(1) == n)
    out = {}
    for key in FIELDS:
        x = z[key]
        assert x.shape[:2] == (60, 40 if key == 'changed' else 212)
        if key == 'changed':
            out[key] = x.reshape(60, 2, 20, *x.shape[2:]).sum(2, dtype='u2')
        else:
            out[key] = np.stack([np.where((ids == j).reshape(60, 212, *([1]*(x.ndim-2))),
                                           x, 0).sum(1, dtype='u2') for j in range(5)], axis=1)
    return out


def reference(split):
    with np.load(ROOT/'results'/'confidence'/(split+'.npz'), allow_pickle=False) as ref:
        return {k: ref[k] for k in (*FIELDS, 'phase')}


def replay():
    from measure import build
    data = []
    for split in SPLITS:
        x = build(split)
        ref = reference(split)
        assert np.array_equal(x['phase'], ref['phase'])
        for k in FIELDS:
            assert x[k].max() <= 256
            assert np.array_equal(x[k].sum(2)[..., :2], ref[k][..., :2]), (split, k)
        data.append(aggregate(x))
    return {k: np.stack([d[k] for d in data]) for k in FIELDS}


def audit(z):
    assert set(z) == set(FIELDS)
    for k in FIELDS:
        x = z[k]
        assert x.dtype == np.uint16 and x.shape == (3, 60, 2 if k == 'changed' else 5, 4, 4)
    for i, split in enumerate(SPLITS):
        ref = aggregate(reference(split))
        for k in FIELDS:
            assert np.array_equal(z[k][i].sum(2)[..., :2], ref[k][..., :2]), (split, k)
    err, damaged, moved = [z[k].astype('i8') for k in FIELDS]
    total = np.array(N[:5])[:, None, None] * 256
    known = err[..., :1]
    recovered = known - err + damaged
    assert (err <= total).all() and (moved <= 20*256).all()
    assert not damaged[..., 0].any() and not moved[..., 0].any()
    assert (damaged <= total-known).all()
    assert ((recovered >= 0) & (recovered <= known)).all()
    # Along one direction each trit crosses thresholds monotonically. Once
    # spoiled, a known-correct trit cannot return by increasing that gain.
    for v in (damaged, moved):
        assert (v[..., 2:] <= v[..., 1:2]).all()
        assert (v[..., :2, 2] <= v[..., :2, 3]).all()
        assert (v[..., 2:, 2] >= v[..., 2:, 3]).all()
    return err, recovered, damaged, moved


def report(z):
    err, recovered, damaged, moved = audit(z)
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['bank', 'phase', 'lambda', 'metric', 'cells', *ARMS,
                     *['clock_minus_'+k+'_pp' for k in ARMS[:3]],
                     *[k+'_'+s for k in ARMS[1:] for s in ('recovered', 'damaged')],
                     *['clock_fewer_errors_seeds_vs_'+k for k in ARMS[:3]]])
    test = []
    for i, split in enumerate(SPLITS):
        for j, phase in enumerate(PHASES):
            for k, group in enumerate(GROUPS):
                g = slice(None) if k == 4 else slice(k, k+1)
                cells = 60*N[j]*(1024 if k == 4 else 256)
                x = err[i, :, j, g] if j < 5 else moved[i, :, j-5, g]
                per_seed = x.reshape(5, -1, 4).sum(1)
                counts = per_seed.sum(0)
                diff = (counts[3] - counts[:3])*100/cells
                details = ['']*9
                if j < 5:
                    details = [v[i, :, j, g, arm].sum() for arm in range(1, 4)
                               for v in (recovered, damaged)]
                    details.extend((per_seed[:, 3:] < per_seed[:, :3]).sum(0))
                writer.writerow([split, phase, group, 'errors' if j < 5 else 'changed', cells,
                                 *counts, *[f'{n:+.6f}' for n in diff], *details])
                if k == 4:
                    print(split, phase, *[f'{v*100/cells:.3f}' for v in counts])
                    if i > 0 and j == 0:
                        test.append(bool((counts[3] < counts[:3]).all()))
    assert len(test) == 2
    print('Primary criterion (second, third):', *test, 'joint:', all(test))
    return stream.getvalue().encode('utf-8')


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='Read-only recount with NumPy only')
    args = parser.parse_args()
    seals()
    counts = HERE/'counts.npz'
    table = HERE/'results.csv'
    if args.verify:
        with np.load(counts, allow_pickle=False) as file:
            raw = report(dict(file))
        assert table.read_bytes() == raw
        print('Counts and CSV verified')
    else:
        z = replay()
        raw = report(z)
        if counts.exists():
            with np.load(counts, allow_pickle=False) as file:
                assert set(file.files) == set(z)
                for key in z:
                    assert np.array_equal(z[key], file[key]), key
        else:
            with counts.open('xb') as file:
                np.savez_compressed(file, **z)
        if table.exists():
            assert table.read_bytes() == raw
        else:
            with table.open('xb') as file:
                file.write(raw)
        print('Full replay complete')


if __name__ == '__main__':
    main()
