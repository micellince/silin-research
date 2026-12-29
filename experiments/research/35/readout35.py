"""Independent score calculation on archived ternary pulses, NumPy only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def decode(arr):
    negative, positive = np.unpackbits(arr, axis=-1).astype('i4')
    assert not (negative & positive).any()
    return positive-negative


def evaluate(m):
    # person, fact, topic and four calendar configurations remain separate.
    expected = np.array([[1,1,-1,-1],[-1,-1,1,1]])
    val = m * expected[None,None,:,None,None,:]
    signs = np.where(m>1e-6,1,np.where(m< -1e-6,-1,0))
    summary = {}
    for name, region in [('familiar',slice(12)),('varied',slice(12,24))]:
        a = val[...,region,:]
        groups = (a>1.e-6).all(2)
        complete = groups.all(-1)
        assert complete.shape == (5,3,2,12)
        diff = (a[:,:,0]+a[:,:,1]).sum(-1)/8.
        summary[name] = {
            'eight':int(complete.sum()),'topics':complete.sum((0,1,2)).tolist(),
            'relative':int((diff>1.e-6).sum()),'ties':int((np.abs(diff)<=1.e-6).sum()),
            'disturbance':float((signs[...,region,::2]!=signs[...,region,1::2]).mean()),
            'sensitivity':float((signs[...,region,:2]!=signs[...,region,2:]).mean()),
            'other_tight':int(groups[...,::2].all(-1).sum()),
            'other_calm':int(groups[...,1::2].all(-1).sum()),
            'same':int((groups[...,0] & groups[...,3]).sum()),
            'opposing':int((groups[...,1] & groups[...,2]).sum())}
    return summary


def audit(folder):
    for row in (ROOT/'readout-seal.sha256').read_text().splitlines():
        digest, name = row.split()
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    questions = json.loads((ROOT/'role_holdout/questions.json').read_text())
    with np.load(ROOT/'role35.npz') as z:
        lookup = list(z['text'][0])
        order = [[lookup.index(q) for q in rec[1:]] for rec in questions]
        active = z['active']
    with np.load(folder/'evidence.npz') as h:
        x,y = decode(h['signal']), decode(h['targets'])
    assert x.shape == (5,3,2,2,7,2,96,256)
    values = np.empty(x.shape[:-1])
    for i,j in np.ndindex(5,3):
        a,b = x[i,j], y[i,j]
        denom = np.linalg.norm(a,axis=-1)[...,None] * np.linalg.norm(b,axis=-1)
        votes = (a@b.T) / np.maximum(denom,1.e-12)
        values[i,j] = (votes[...,::2]-votes[...,1::2]).mean(-1)
    reference = json.loads((folder/'scores.json').read_text())
    names = ['original','first','matched','other','contrast','minus_stem','whole_minus_other']
    result = {}
    for c, port in enumerate(('B','C')):
        for j, name in enumerate(names):
            score = evaluate(values[:,:,:,:,j,c][...,order])
            for section, row in score.items():
                for key, v in row.items():
                    assert v == reference[section][name][port][key], (port,name,section,key,v)
        a, b = values[:,:,:,:,2,c], values[:,:,:,:,3,c]
        diff = np.where(active, a-b, values[:,:,:,:,0,c])
        result[port] = evaluate(diff[...,order])
    return result


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=ROOT/'results/role')
    args = cli.parse_args()
    rows = audit(args.out)
    path = args.out/'readout.json'
    if path.is_file():
        assert json.loads(path.read_text()) == rows
    else:
        with path.open('x') as f:
            json.dump(rows,f,indent=2)
            f.write('\n')
    for port, row in rows.items():
        for mode, c in row.items():
            print(port,mode, c['eight'],c['opposing'],c['same'],round(c['disturbance'],3))
