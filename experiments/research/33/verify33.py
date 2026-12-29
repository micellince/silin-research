"""Check the stored traces. With --refit, regenerate every array in a clean directory."""
import argparse
import shutil
import tempfile
import subprocess
from run33 import R, ROOT, OUT, SIZES, np, json, sys, paths, lock, Path
from measure33 import main as measure, fixed_width, subset, view
from audit33 import measure as distances
from box33 import write


def transfer_audit():
    """Check stored cross-initialization predictions and compare equal readout widths."""
    report = json.loads((OUT/'transfer.json').read_text())
    views = {}
    for n in SIZES:
        with np.load(OUT/f'n{n}.npz') as a, np.load(OUT/f'transfer{n}.npz') as b:
            ref, orig, q = a['zero_ref'], a['zero_live'], b['snapshots']
        row = report[str(n)]
        assert q.shape == orig.shape and q.dtype == np.int8
        assert q.min() >= -1 and q.max() <= 1
        assert row['transfer'] == distances(ref, q)
        assert row['within'] == distances(ref, orig)
        assert row['transfer']['identity'] == view(ref, q)
        assert abs(row['same_history'] - (orig != q).mean()) < 1e-14
        assert abs(row['other_history'] - (orig != q[np.arange(len(q)) ^ 1]).mean()) < 1e-14
        v = dict(projection81=fixed_width(ref, q, n), sample4=subset(ref, q, 4))
        if n >= 9:
            v['sample81'] = subset(ref, q, 81)
        views[str(n)] = v
        print(n, 'transfer %', round(view(ref, q)*100, 2),
              {k: round(x['mean']*100, 2) for k, x in v.items()})
    dest = OUT/'transfer_views.json'
    if dest.exists():
        assert views == json.loads(dest.read_text())
    else:
        write(dest, views)


def refit():
    with tempfile.TemporaryDirectory() as directory:
        fresh = Path(directory)
        for src in paths():
            dst = fresh / src.relative_to(R)
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
        subprocess.run([sys.executable, '-B', 'run33.py', '--seal'], cwd=fresh/'33', check=True)
        replay = fresh / '33/results'
        assert json.loads((replay/'inputs.json').read_text()) == lock()
        total = 0
        for n in SIZES:
            key = f'n{n}.npz'
            with np.load(OUT/key) as old, np.load(replay/key) as new:
                assert set(old.files) == set(new.files)
                for name in old.files:
                    a, b = old[name], new[name]
                    assert a.dtype == b.dtype and np.array_equal(a, b), (key, name)
                    total += 1
            a, b = [json.loads((p/f'n{n}.json').read_text()) for p in (OUT, replay)]
            for field in ('train_s', 'run_s', 'timing'):
                a.pop(field)
                b.pop(field)
            assert a == b, n
        print(f'Clean refit reproduced all {total} arrays and non-timing metadata.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Do not disable assertions.')
    assert (OUT/'measurements.json').is_file()
    measure(OUT)
    transfer_audit()
    print('Saved measurements, independent centroid checks and input digests agree.')
    if args.refit:
        refit()
