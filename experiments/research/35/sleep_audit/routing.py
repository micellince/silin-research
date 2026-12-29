"""Reconstruct routing without learning a predictor or calling the sleep module."""
import os,sys,json
from pathlib import Path
for x in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[x]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from joint35 import material
from route35 import Routing, CONFIG
from corpus35 import t,tri,SEEDS


def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def route(c,events,test):
    # Only ternary questions and replies reach the reconstruction. No row IDs.
    m=t.zeros(1,1,1024)
    keys,values=[],[]
    for x,y in events:
        prev=tri(m,c.theta)
        keys.append(c.bind(x,prev).numpy().ravel())
        r=c.content(y)
        values.append(r.numpy().ravel())
        offset=c.decay*m+c.gain*(.32*x+.14*c.mix(prev)+c.bias)
        m=offset+c.gain*c.expand(r)
    k=unit(np.stack(keys).astype(float))
    v=np.stack(values).astype(float)
    yc=v-v.mean(0)
    cov=(k-k.mean(0)).T@yc
    val,vec=np.linalg.eigh(cov.T@cov)
    right=vec[:,-1]
    left=cov@right
    mask=yc@right>0
    if mask.sum()>len(k)//2:
        mask=~mask
        left=-left
    ratio=np.sqrt(val[-1]/val[-2])
    assert ratio>=2 and min(mask.sum(),(~mask).sum())>=4
    query=unit(c.bind(test,tri(m,c.theta)).numpy()[0].astype(float))
    choose=(query-k.mean(0))@left>0
    # Always pick the numerically smaller group, regardless of the query.
    x=k[mask]-k[mask].mean(0)
    y=v[mask]-v[mask].mean(0)
    drive=(query-k[mask].mean(0))@(x.T@y)
    b=16*unit(drive)
    b=(b>.42).astype(float)-(b<-.42).astype(float)
    return mask,choose,ratio,b


@t.no_grad()
def inspect():
    with np.load(ROOT/'results/sleep/evidence.npz') as f:
        saved=f['margin'][:,:,3,:,:,1]
        diag=f['meta'][:,:,3]
    facts=np.array([q for q in range(60) if q%6 in (1,2,3,4)])
    n=0
    results=[]
    scores=np.empty_like(saved,dtype=float)
    for s,seed in enumerate(SEEDS):
        c=Routing(CONFIG['linear_ctx'],seed)
        for fold in range(3):
            z,streams,questions,readout,_,_=material(seed,fold)
            tests=[questions[:16],questions[16:],facts,60+facts,120+facts,np.arange(180,200),np.arange(200,220)]
            for i,story in enumerate(streams['interleaved']):
                h,f=divmod(i,2)
                ev=z[story].reshape(92,2,1,1,1024)
                x=z[np.concatenate(tests)][None]
                group,which,ratio,b=route(c,ev,x)
                # Ground truth is used only below this point.
                match=(group==(story[:,0]>=280)).mean()
                assert np.isclose(match,diag[s,fold,h,f,2])
                assert abs(ratio-diag[s,fold,h,f,1])<1e-5
                refs=unit(c.content(z[readout]).numpy().astype(float))
                sim=(unit(b[:32])@refs.T).reshape(2,8,2,4,2)
                scores[s,fold,h,f]=(sim[...,0]-sim[...,1]).mean(-1)
                results.append([int(group.sum()),*[int(y.sum()) for y in
                   np.split(which,np.cumsum([len(y) for y in tests])[:-1])]])
                n+=1
    counts=np.array(results)
    assert (counts[:,1:3]==16).all()
    error=np.abs(scores-saved)
    assert ((scores>1e-6)==(saved>1e-6)).all() and ((scores< -1e-6)==(saved< -1e-6)).all()
    return dict(histories=n,smallest=int(counts[:,0].min()),largest=int(counts[:,0].max()),
        always_smaller_margin_count=scores.size,max_abs_error=float(error.max()),
        smaller=dict(zip(('explicit','implicit','old_exact','old_near','old_casual','unknown_near','unknown_far'),
          [[int(x),n*len(q)] for x,q in zip(counts[:,1:].sum(0),tests)])))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    print(json.dumps(inspect(),indent=2))
