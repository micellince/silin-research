"""A fully synthetic factorial fixture. No user archive is read by this module."""
from pathlib import Path
import os, sys, json, hashlib
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch as t
import torch.nn.functional as F
t.set_num_threads(1)
ROOT=Path(__file__).resolve().parent
R=ROOT.parent
OUT=ROOT/'results'
SEEDS=(19,71,233,509,997)
IX=np.array([[6*g+i,6*g+i+1] for g in range(10) for i in (1,3)])
TARGET=IX.reshape(-1)
NAMES=('original','near','casual')
CACHE=ROOT/'frozen.npz'
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p,x):
    p=Path(p)
    if p.exists():
        if json.loads(p.read_text())!=x: raise RuntimeError(f'Changing an existing result: {p}')
        return
    with p.open('x',encoding='utf8') as f:
        json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')

def tsv(name,n):
    cells=[line.split('\t') for line in (ROOT/name).read_text().splitlines()]
    assert np.shape(cells)==(n,2)
    return np.array(cells).T

def texts():
    qa=np.array(json.loads((R/'34/material.json').read_text())).reshape(60,2)
    q,r=qa.T
    tests=np.r_[q,tsv('probes.tsv',60).flatten(),tsv('unknown.tsv',20).flatten()]
    full=np.r_[tests,r]
    assert len(full)==len(set(full))==280 and all(s.strip()==s and s for s in full)
    return full

def encode():
    sys.path.insert(0,str(R/'28'))
    from lab import Encoder,CHECKS
    enc=Encoder()
    x=texts()
    raw=np.stack([enc(s).numpy() for s in x])
    with np.load(R/'34/cache.npz') as z:
        assert np.array_equal(z['raw'][::2],raw[:60]) and np.array_equal(z['raw'][1::2],raw[220:])
    if CACHE.exists():
        with np.load(CACHE) as z:
            assert np.array_equal(raw,z['raw']) and np.array_equal(x,z['texts'])
    else:
        np.savez_compressed(CACHE,texts=x,raw=raw,checks=json.dumps(CHECKS))

def tri(x,theta=.42):
    return (x>theta).float()-(x< -theta).float()

def generator(s):
    return t.Generator().manual_seed(int(s))

def entrance(raw):
    axes=t.load(R/'30/results/projection.pt',map_location='cpu',weights_only=True)
    c=raw-axes['center']
    extra=t.randn(512,45,generator=generator(31009))
    q81=t.cat((tri(6*F.normalize(c@axes['basis'],dim=-1)),tri(F.normalize(c,dim=-1)@extra)),dim=-1)
    return q81,F.normalize(c,dim=-1)

class Bank:
    def __init__(self):
        with np.load(CACHE,allow_pickle=False) as z:
            assert np.array_equal(z['texts'],texts()) and z['raw'].shape==(280,512)
            self.raw=t.tensor(z['raw'],dtype=t.float32)
        self.narrow,self.wide=entrance(self.raw)
        assert t.unique(self.narrow,dim=0).shape[0]==280
    def project(self,seed,d,wide=False):
        codes=self.wide if wide else self.narrow
        w=t.randn(4096,codes.shape[1],generator=generator(33000+seed))[:d]
        return tri(F.normalize(codes,dim=-1)@w.T)

def histories(seed):
    # Balanced order and association of the other nineteen pairs. For each
    # target pair we have four worlds. The original world is shared, so only
    # 1 + 20*3 = 61 distinct streams are needed. Columns are separate Q/R IDs.
    base=np.tile(np.arange(60)[:,None],(1,2))
    flags=np.random.default_rng(34000+seed).permutation(np.repeat(np.arange(4),5))
    for idx,f in zip(IX,flags):
        if f//2: base[idx]=base[idx[::-1]]
        if f%2: base[idx,1]=base[idx[::-1],1]
    worlds=[base]
    for variant in ('pair','order','both'):
        for idx in IX:
            v=base.copy()
            if variant in ('order','both'): v[idx]=v[idx[::-1]]
            if variant in ('pair','both'): v[idx,1]=v[idx[::-1],1]
            worlds.append(v)
    h=np.stack(worlds)
    gold=np.take_along_axis(h[:,:,1],h[:,:,0].argsort(axis=1),axis=1)
    assert np.all(np.sort(h,axis=1)==np.arange(60)[None,:,None])
    for i,idx in enumerate(IX):
        a,b,c,e=0,1+i,21+i,41+i
        assert np.array_equal(np.where(gold[b]!=gold[a])[0],idx)
        assert np.array_equal(gold[b],gold[e]) and np.array_equal(gold[a],gold[c])
        assert np.array_equal(h[a,:,0],h[b,:,0]) and np.array_equal(h[c,:,0],h[e,:,0])
        assert np.array_equal(h[b,:,1],h[c,:,1]) and np.array_equal(h[a,:,1],h[e,:,1])
        assert np.array_equal(h[a,idx[::-1]],h[c,idx])
    return h,gold

def index_map():
    # Intervention comparisons, ordered as [ordering, changed-pair, version].
    return np.stack([np.column_stack((np.zeros(20,int),np.arange(1,21))),
                     np.column_stack((np.arange(21,41),np.arange(41,61)))])

def pack(x):
    a=np.asarray(x)
    assert np.isin(a,[-1,0,1]).all()
    return np.packbits(np.stack((a<0,a>0)),axis=-1)

def unpack(bits,d):
    a,b=np.unpackbits(bits,count=d,axis=-1).astype(np.int8)
    assert not (a*b).any()
    return b-a

if __name__=='__main__':
    encode()
    bank=Bank()
    print('Frozen vectors match 34.',bank.raw.shape,bank.narrow.shape)
    for s in SEEDS:
        histories(s)
