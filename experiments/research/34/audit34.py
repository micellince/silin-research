"""Independent NumPy audit. No training, model imports or output files.

The returned ratios are fractions. 'cross' flips only the nuisance condition
of the old reference and always keeps the target label orientation.
"""
from pathlib import Path
import argparse
import json

import numpy as np


ROOT = Path(__file__).resolve().parent
CASES = ('g9_42', 'g16_42', 'g32_42', 'g64_42', 'g32_30', 'g64_30',
         'g32_54', 'g64_54', 'r32_42', 'r64_42', 'off32_42', 'off64_42')
VIEWS = 128


def check_ids(ids):
    """Check each six-turn block and the orthogonal design from the saved IDs."""
    assert ids.shape == (2, 2, 5, 60, 2) and ids.dtype.kind in 'iu'
    original = np.arange(120).reshape(10, 6, 2)
    for rows in ids.reshape(-1, 10, 6, 2):
        assert np.array_equal(rows[:, [0, 5]], original[:, [0, 5]])
        # Swaps never cross a two-turn group or mix questions with replies.
        groups = rows[:, 1:5].reshape(20, 2, 2)
        assert np.array_equal(np.sort(groups, axis=1), original[:, 1:5].reshape(20, 2, 2))
        bits = (groups[:, 0] > groups[:, 1]).astype(int)
        # Joint balance of Q and R orientation implies balance of Q and pairing.
        assert (np.bincount(2 * bits[:, 0] + bits[:, 1], minlength=4) == 5).all()
    flip = np.arange(60).reshape(10, 6)[:, [0, 2, 1, 4, 3, 5]].ravel()
    assert np.array_equal(ids[:, 0].take(flip, axis=2), ids[:, 1])
    assert np.array_equal(ids[0, ..., 0], ids[1, ..., 0])
    assert np.array_equal(ids[0, ..., 1].take(flip, axis=2), ids[1, ..., 1])


def check_graph(stored, n, rewired):
    grid = np.arange(1, n * n + 1).reshape(n, n)
    ideal = np.lib.stride_tricks.sliding_window_view(np.pad(grid, 2), (5, 5)).reshape(-1, 25)
    assert stored.shape == ideal.shape and stored.dtype.kind in 'iu'
    assert np.array_equal(stored[:, 12], grid.ravel())
    assert np.array_equal(stored == 0, ideal == 0)
    assert np.array_equal(np.bincount(stored.ravel()), np.bincount(ideal.ravel()))
    ordered = np.sort(stored, axis=1)
    assert not ((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] > 0)).any()
    assert (not np.array_equal(stored, ideal)) == rewired


def decode(arr, n):
    # File axes: sign, P, (seed, O), view, packed site. Return P,O,seed,view,site.
    assert arr.shape == (2, 2, 10, VIEWS, (n * n + 7) // 8) and arr.dtype == np.uint8
    assert not np.bitwise_and(arr[0], arr[1]).any()
    bits = np.unpackbits(arr, axis=-1, bitorder='big')
    assert not bits[..., n * n:].any()
    values = bits[1, ..., :n*n].astype(np.int8) - bits[0, ..., :n*n].astype(np.int8)
    return values.reshape(2, 5, 2, VIEWS, n*n).swapaxes(1, 2)


def score(prototypes, test):
    """Axes: nuisance condition, target, seed, (view), site."""
    results = {}
    for cross, label in enumerate(('matched', 'cross')):
        wins = 0
        for context, target, seed in np.ndindex(2, 2, 5):
            x = test[context, target, seed].astype(np.int32) * VIEWS
            p = prototypes[context ^ cross, :, seed]
            # Differences are <=256. Individual squares fit int32, sums use int64.
            own = np.square(x - p[target]).sum(axis=1, dtype=np.int64)
            other = np.square(x - p[1 - target]).sum(axis=1, dtype=np.int64)
            wins += 2 * int((own < other).sum()) + int((own == other).sum())
        results[label] = wins / (2 * 2 * 2 * 5 * VIEWS)
    return results


def audit(path):
    path = Path(path)
    if path.stem not in CASES:
        raise ValueError(f'Unexpected case {path.name}')
    tag, threshold = path.stem.split('_')
    n = int(tag.lstrip('grof'))
    with np.load(path, allow_pickle=False) as z:
        assert z['n'].item() == n and z['tau'].item() == int(threshold) / 100
        check_ids(z['ids'])
        adj = z['adj']
        check_graph(adj, n, tag.startswith('r'))
        assert z['effective_parameters'].item() == 5 * np.count_nonzero(adj) + 2 * n*n + 2
        assert np.isfinite(z['loss']).all()
        prototypes = decode(z['ref'], n).sum(axis=-2, dtype=np.int32)
        test = decode(z['new'], n)
        decode(z['live'], n)
    return {'order': score(prototypes, test),
            'pair': score(prototypes.swapaxes(0, 1), test.swapaxes(0, 1))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='*', type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O to enable checks.')
    files = args.files or [ROOT / 'results' / (case + '.npz') for case in CASES]
    print(json.dumps({p.stem: audit(p) for p in files}, allow_nan=False))
