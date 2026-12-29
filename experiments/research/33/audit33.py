"""Independent NumPy audit of saved Silin 33 snapshots. No model imports or fitting.

Run python3 -B audit33.py (all sizes), or name one or more n{side}.npz files.
The JSON output reports fractions, not percentages. The delayed probe uses
the original train_ref centroids, so the identity reference does not move.
"""
import argparse
import json
from pathlib import Path

import numpy as np


SIDES = (2, 4, 6, 9, 16, 32, 64)
ROOT = Path(__file__).resolve().parent
PAIRS, TOPICS = 5, 32
VIEWS = 2 * TOPICS * 2  # history order, topic, question
SHUFFLES, SEED = 1024, 33017


def checked(store, key, side):
    x = store[key]
    if x.dtype != np.int8 or x.shape != (2 * PAIRS, VIEWS, side**2):
        raise ValueError(f'{key}: unexpected dtype {x.dtype}, shape {x.shape}')
    if x.min() < -1 or x.max() > 1:
        raise ValueError(f'{key}: non-ternary snapshot')
    return x


def shuffled_baseline(sign):
    """Swap anonymous live labels within a pair, together for all four views.

    Distances to the two fixed reference means are unchanged. Swapping the
    two identities negates every non-tied sign in that group. Grouping before
    permutation avoids repeatedly materializing large arrays of snapshots.
    """
    grouped = sign.reshape(PAIRS, 2, 2, TOPICS, 2).sum(axis=(1, 2, 4))
    rng = np.random.default_rng(SEED)
    flips = 1 - 2 * rng.integers(2, size=(SHUFFLES, PAIRS, TOPICS), dtype=np.int8)
    null = 0.5 + (flips * grouped).sum(axis=(1, 2)) / (2 * sign.size)
    lo, hi = np.quantile(null, (0.05, 0.95))
    return dict(mean=float(null.mean()), p05=float(lo), p95=float(hi))


def measure(ref, live):
    # Multiplying both distances by VIEWS**2 preserves ties exactly. Work on
    # one person at a time to bound temporary memory even at 64 x 64.
    sums = ref.sum(axis=1, dtype=np.int64)
    sign = np.empty((2 * PAIRS, VIEWS), dtype=np.int8)
    counts = []
    for i, rows in enumerate(live):
        scaled = rows.astype(np.int64) * VIEWS
        own = np.square(scaled - sums[i]).sum(axis=1)
        other = np.square(scaled - sums[i ^ 1]).sum(axis=1)
        sign[i] = np.sign(other - own)
        counts.append(len({row.tobytes() for row in rows}))
    pair_rates = 0.5 + 0.5 * sign.reshape(PAIRS, -1).mean(axis=1)
    return dict(identity=float(pair_rates.mean()), per_pair=pair_rates.tolist(),
                n=int(sign.size), ties=int((sign == 0).sum()),
                cell_difference=float((live[::2] != live[1::2]).mean()),
                distinct_mean=float(np.mean(counts)), distinct_per_person=counts,
                shuffled=shuffled_baseline(sign))


def audit(path):
    side = next((n for n in SIDES if path.name == f'n{n}.npz'), None)
    if side is None:
        raise ValueError(f'Expected n{{side}}.npz, got {path.name}')
    result = dict(side=side)
    with np.load(path, allow_pickle=False) as store:
        for mode in ('train', 'frozen', 'zero'):
            ref = checked(store, mode + '_ref', side)
            result[mode] = measure(ref, checked(store, mode + '_live', side))
            if mode == 'train':
                result['train_lag8'] = measure(ref, checked(store, 'train_lag8', side))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='*', type=Path)
    files = parser.parse_args().files or [ROOT / 'results' / f'n{n}.npz' for n in SIDES]
    print(json.dumps(dict(shuffles=SHUFFLES, seed=SEED,
                          sizes=[audit(path) for path in files]),
                     allow_nan=False, indent=2))
