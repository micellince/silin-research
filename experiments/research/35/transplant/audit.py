"""Standalone NumPy scorer. Requires only evidence.npz, no model, labels or catalog."""
import os,sys,json,hashlib
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
EPS=1.e-6


def unit(x):
    a=x.astype(float)
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)


def sign(x):
    return (x>EPS).astype(int)-(x< -EPS).astype(int)


def calc(x,refs):
    # x: pair, short-state source, relevant long-state source, question, symbol.
    cos=np.einsum('pijqd,prd->pijqr',unit(x),unit(refs))
    score=(cos[...,::2]-cos[...,1::2]).mean(-1)
    g,a,b,h=(score[:,i,j] for i,j in np.ndindex(2,2))
    left,scross0,scross1,right=map(sign,(g,a,b,h))
    opposite=(left*right==-1)
    same=(left*right==1)
    tied=(scross0*scross1==0)
    long0,long1=scross0==right,scross1==left
    short0,short1=scross0==left,scross1==right

    def summary(mask):
        n=int(mask.sum())
        follow_l=int((long0&mask).sum()+(long1&mask).sum())
        follow_m=int((short0&mask).sum()+(short1&mask).sum())
        l=int((long0&long1&mask).sum())
        m=int((short0&short1&mask).sum())
        tie=int((mask&tied).sum())
        split=int((mask&~tied&((long0&short1)|(long1&short0))).sum())
        assert l+m+tie+split==n
        return dict(n=n,both_long=l,both_short=m,split=split,any_tie=tie,
            directed_long=follow_l,directed_short=follow_m,directed_tied=2*n-follow_l-follow_m)

    m_effect=((b-g)+(h-a))/2
    l_effect=((a-g)+(h-b))/2
    assert np.allclose(m_effect+l_effect,h-g)
    reverse=(left*scross0<0)|(right*scross1<0)
    between=lambda x:float(np.mean(abs(x)))
    changed=lambda i:float(np.mean(np.diff(x,axis=i)!=0))
    return dict(total=g.size,endpoint_tie=int((~(opposite|same)).sum()),
        opposite=summary(opposite),strong_opposite=summary(opposite&(abs(g)>=.02)&(abs(h)>=.02)),
        same=dict(n=int(same.sum()),any_reversal=int((same&reverse).sum()),
                  any_tie=int((same&tied).sum()),both_unchanged=int((same&long0&long1).sum())),
        absolute_means=dict(short=between(m_effect),long=between(l_effect),
                           interaction=between(h-b-a+g),original_difference=between(h-g)),
        fraction_trits_changed=dict(short=changed(1),long=changed(2)),
        by_seed=[summary(
                 opposite & (np.arange(len(g))[:,None]//6==i)) for i in range(5)])


def check(source=False):
    with np.load(HERE/'evidence.npz',allow_pickle=False) as z:
        refs=z['refs']
        bits=z['trits']
        history=z['history']
        small=z['small']
        q=z['probe']
        prev=z['previous']
        assert z['index'].tolist()==[[s,k,f] for s in (19,71,233,509,997) for k,f in np.ndindex(3,2)]
        if source:
            for name,digest in json.loads(z['source'].item()).items():
                assert hashlib.sha256((HERE.parent/name).read_bytes()).hexdigest()==digest
    assert bits.shape==(30,2,2,2,2,2,2,32,32)
    assert not (bits[:,0]&bits[:,1]).any() and np.isin(refs,[-1,0,1]).all()
    assert history.shape==(30,2,92,2) and refs.shape==(30,8,256)
    for i,(u,v) in enumerate(history):
        assert np.array_equal(u[:,0],v[:,0]) and np.array_equal(np.sort(u[:,1]),np.sort(v[:,1]))
        habit=u[:,0]>=280
        assert habit.sum()==32 and (u[:,1]!=v[:,1]).tolist()==habit.tolist()
        assert (u[habit,1]^1==v[habit,1]).all() and (u[habit,0]%2==u[habit,1]%2).all()
        assert set(u.flatten()).isdisjoint(q[i]) and len(set(q[i]))==32
        if i%2: assert np.array_equal(history[i-1][:,habit],history[i][:,habit])
    x=(np.unpackbits(bits[:,1],axis=-1).astype('i1')-np.unpackbits(bits[:,0],axis=-1).astype('i1'))
    assert np.array_equal(x[:,0],x[:,1])
    assert np.array_equal(x[:,0,:,:,0,0],x[:,0,:,:,1,0])
    assert np.array_equal(x[:,0,:,0,:,1],x[:,0,:,1,:,1])
    assert np.array_equal(small[:,0],small[:,1]) and np.array_equal(small[:,:,:,0],small[:,:,:,1])
    out={'all_routes_smaller':bool(small.all()),'previous_trit_change':float(np.mean(prev[:,0]!=prev[:,1]))}
    for name,symbols in [('B',x[:,0,:,:,0,0]),('C',x[:,0,:,0,:,1])]:
        out[name]={label:calc(symbols[:,:,:,k*16:(k+1)*16],refs)
                   for k,label in enumerate(['explicit','implicit'])}
    return out


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    print(json.dumps(check('--source' in sys.argv),indent=2))
