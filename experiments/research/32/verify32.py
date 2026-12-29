"""Verify the frozen trial; --refit rebuilds only 32 in an isolated directory."""
from analyze32 import crossed
from evaluate32 import run, ensure_lock, t, OUT, ROOT, R, blind, np, digest, json
from fit32 import names
from pathlib import Path
import argparse
import tempfile
import shutil
import sys
import subprocess


def files():
    return names()+[R/'28/requirements.txt',ROOT/'unseen.npz',ROOT/'test_relay32.py',
                    ROOT/'analyze32.py',ROOT/'verify32.py']


def verify_arrays(a,b):
    with np.load(a) as f,np.load(b) as g:
        assert sorted(f.files)==sorted(g.files)
        for k in f.files:
            assert np.array_equal(f[k],g[k]),(k,a,b)


def refit():
    with tempfile.TemporaryDirectory() as temp:
        for src in files():
            dest=Path(temp)/src.relative_to(R)
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src,dest)
        cwd=Path(temp)/'32'
        copy=cwd/'results'
        for cmd in [['fit32.py'],['fit32.py','--lock'],['evaluate32.py'],['analyze32.py']]:
            subprocess.run([sys.executable,'-B',*cmd],cwd=cwd,check=True,stdout=subprocess.DEVNULL)
        for m in OUT.glob('*.pt'):
            a,b=[t.load(f,weights_only=True,map_location='cpu') for f in (m,copy/m.name)]
            assert set(a)==set(b) and all(t.equal(v,b[k]) for k,v in a.items()),m.name
        for f in ('fit.json','report.json','crossed.json'):
            assert (copy/f).read_bytes()==(OUT/f).read_bytes(),f
        for f in ('scores.npz','trace.npz'):
            verify_arrays(copy/f,OUT/f)
    print('OK: isolated retraining, all heads, reports, decision scores and snapshots.')


def verify():
    ensure_lock()
    if (OUT/'post.json').exists():
        for k,v in json.loads((OUT/'post.json').read_text()).items():
            assert digest(ROOT/k)==v,k
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)
        run(dest)
        crossed(dest)
        for f in ('report.json','crossed.json'):
            assert (dest/f).read_bytes()==(OUT/f).read_bytes()
        for f in ('scores.npz','trace.npz'):
            verify_arrays(dest/f,OUT/f)
    print('OK: frozen data, reproduction, old reference and cyclic comparisons.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--encoder',action='store_true')
    p.add_argument('--refit',action='store_true')
    mode=p.parse_args()
    verify()
    if mode.encoder:
        blind(verify=True)
        print('OK: all 128 new sentences encoded again.')
    if mode.refit:
        refit()
