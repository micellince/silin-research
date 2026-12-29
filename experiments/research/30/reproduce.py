"""Rebuild in a temporary sibling tree. Do not replace the original locks."""
from pathlib import Path
import tempfile
import sys
import os
import shutil
import subprocess
import json
from model import ROOT, OUT, t
from material import np

FILES28=('network.py','lab.py','score.py','corpus.py','probes.py','results/encoded.npz','requirements.txt')
FILES29=('probe_inputs.npz',)


def baseline_files():
    return [ROOT.parent/n/path for n,lst in [('28',FILES28),('29',FILES29)] for path in lst]


def run():
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        files=[*baseline_files(),*ROOT.glob('*.py'),*ROOT.glob('*.npz'),ROOT/'PLAN.md',ROOT/'heldout.json']
        for path in files:
            target=tmp/path.relative_to(ROOT.parent)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
        dest=tmp/'30'/'results'
        dest.mkdir()
        for command in (['train.py'],['mixed.py'],['assess.py'],['challenge.py','--lock'],
                        ['challenge.py'],['diagnose.py'],['traces.py']):
            subprocess.run([sys.executable,'-B',*command],cwd=tmp/'30',check=True,
                           env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        for p in dest.glob('*.pt'):
            def state(file):
                return t.load(file,weights_only=True,map_location='cpu')['weights']
            actual=state(p)
            original=state(OUT/p.name)
            assert set(actual)==set(original) and all(t.equal(v,original[k]) for k,v in actual.items()),p
        for p in dest.glob('*.npz'):
            with np.load(p) as a,np.load(OUT/p.name) as b:
                assert sorted(a.files)==sorted(b.files)
                assert all(np.array_equal(a[k],b[k]) for k in a.files),p
        for p in dest.glob('*.json'):
            if p.name!='lock.json':
                assert json.loads(p.read_text())==json.loads((OUT/p.name).read_text()),p
        print('All trainable weights, EMA parameters, scores, traces and metrics reproduced exactly.')


if __name__=='__main__':
    run()
