"""Matched counterfactuals for the local readout, with the same input stream."""
import argparse
import time
from sleeptest35 import (alt_material, run_one, material, SEEDS, OUT, HEADS, np, Path,
                         save, save_ev)

FOLDER = OUT / 'matched'
MODES = ('shared', 'distinct', 'half', 'actual')


def matched(seed, fold, base):
    _, stories, *_ = base
    code, common = alt_material(seed, fold, base, None, 'same_vocabulary')
    # Fact identity is unused in this condition. Do not count it twice.
    assert np.array_equal(common[::2], common[1::2])
    common = common[::2].copy()
    fact = common[0, :, 0] < 280
    assert fact.sum() == 32 and np.array_equal(common[0, :, 0], common[1, :, 0])
    assert np.array_equal(common[0, fact], common[1, fact])
    original = dict(stories['facts'][0])
    actual = np.array([original[x] for x in common[0, fact, 0]])
    rng = np.random.default_rng(359751+seed+fold)
    chosen = rng.permutation(actual)[:16]
    ids, inv, counts = np.unique(common[0, fact, 1], return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    assert len(ids) == 16 and (counts == 2).all()
    mix = ids.copy()
    subset = rng.permutation(16)[:8]
    mix[subset] = chosen[subset]
    for name, labels in zip(MODES, [ids[inv], chosen[inv], mix[inv], actual]):
        stream = common.copy()
        stream[:, fact, 1] = labels
        assert np.array_equal(stream[:, ~fact], common[:, ~fact])
        if name != 'actual':
            # Repetition pattern among distractors is preserved, down to the positions.
            assert np.array_equal(labels[None] == labels[:, None], inv[None] == inv[:, None])
        yield code, stream


def simulate():
    started = time.monotonic()
    trials = []
    for seed in SEEDS:
        for fold in range(3):
            base = material(seed, fold)
            for code, streams in matched(seed, fold, base):
                for stream in streams:
                    trials.append(run_one(seed, code, stream, *base[2:4], False))
        print(seed, round(time.monotonic()-started, 1), flush=True)
    margin, meta = zip(*trials)
    return dict(margin=np.stack(margin).reshape(5, 3, len(MODES), 2, len(HEADS), 2, 8, 2),
                meta=np.stack(meta).reshape(5, 3, len(MODES), 2, 5))


def report(ev):
    with np.load(OUT/'sleep/evidence.npz') as z:
        for k in ('margin','meta'):
            assert np.allclose(ev[k][:,:,0], z[k][:,:,5,:,0], rtol=0, atol=1.e-6)
    result = {}
    for i, name in enumerate(MODES):
        a = ev['meta'][:,:,i]
        alignment = ev['margin'][:,:,i] * np.array([[1,-1],[-1,1]])[None,None,:,None,None,None,:]
        passed = (alignment > 1.e-6).all((2,-1))
        row = dict(active=int(a[...,0].sum()), gap=float(a[...,1].mean()))
        for j, task in enumerate(('explicit','implicit')):
            row[task] = {h:int(passed[:,:,k,j].sum()) for k,h in enumerate(HEADS)}
        result[name] = row
        print(name, row)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--out', type=Path, default=FOLDER)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.verify:
        save_ev(args.out,'evidence',simulate())
    with np.load(args.out/'evidence.npz') as f:
        save(args.out/'scores.json',report(dict(f)))
