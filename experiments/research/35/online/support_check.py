"""Post hoc diagnostic only. No threshold is searched or fitted."""
from online35 import KEYS, HERE
from corpus35 import np, TARGET, save
import argparse
from pathlib import Path


def auc(score, stop):
    known = score[:, 120 + TARGET, None]
    novel = score[:, None, stop-20:stop]
    return ((known > novel).astype(float) + .5 * (known == novel)).mean(axis=(1,2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=HERE)
    out = p.parse_args().out
    reports = {}
    for k in KEYS:
        with np.load(out/f'rls_{k}.npz', allow_pickle=False) as z:
            support = z['support'][:, 0]
            peaks = np.partition(z['scores'][:, 0], -2, axis=-1)[..., -2:]
        reports[k] = {}
        for label, values in [('support', support), ('top', peaks[..., 1]),
                              ('margin', peaks[..., 1] - peaks[..., 0])]:
            a, b = auc(values, 200), auc(values, 220)
            reports[k][label] = dict(near=float(a.mean()), far=float(b.mean()),
                                     near_seeds=a.tolist(), far_seeds=b.tolist())
            print(k, label, 'near %.4f far %.4f' % (a.mean(), b.mean()))
    save(out/'support_check.json', reports)
