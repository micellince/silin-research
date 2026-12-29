"""Exploratory streaming baseline with two integer accumulators per lane.

This encodes an inductive bias (previous question -> next question, and
question -> reply). It has no learned weights, decoder, gradient or 2D grid.
"""
from code34 import b, np, json, OUT, material, designs, write, SEEDS, Path
from measure34 import analyze
import argparse

WIDTHS=(1,17,63,127,511,1024,4096)
D=WIDTHS[-1]


def address(seed):
    rng=np.random.default_rng(seed+34400)
    a,b=np.where(~np.eye(81,dtype=bool))
    idx=rng.permutation(a.size)[:D]
    return a[idx],b[idx],rng.integers(0,81,D)


def learn(rows,src,dst):
    # rows has shape [pair, order, 60, xy, 81]. All operations use signed
    # integers. Only the previous question and the counts need to survive.
    C=np.zeros((2,2,D),dtype=np.int16)
    L=np.zeros_like(C)
    prev=None
    for step in range(60):
        x,y=rows[:,:,step,0,:],rows[:,:,step,1,:]
        C+=x[...,src]*y[...,dst]
        if prev is not None:
            L+=prev[...,src]*x[...,dst]
        prev=x
    # C should be invariant under order. L should be invariant under pairing.
    assert np.array_equal(C[:,0],C[:,1])
    assert np.array_equal(L[0],L[1])
    return C,L


def stim(items,ack,src,dst,k):
    # Each test starts with the same two fresh statements as for the learned
    # predictor. No access to the last utterance from training.
    x=np.stack([items[:,:2],items[:,1::-1]],0).reshape(64,2,81)
    q=np.tile(items[:,2:],(2,1,1)).reshape(128,81)
    a,b=x[:,0],x[:,1]
    C=(a[:,src]+b[:,src])*ack[:,dst]
    L=a[:,src]*b[:,dst]
    return C.repeat(2,axis=0),L.repeat(2,axis=0),q[:,k]


def make_signals():
    src=material().numpy().astype(np.int16)
    _,ref,live,ack,_=b.data()
    ref,live,ack=[v.numpy().astype(np.int16) for v in (ref,live,ack)]
    ids=designs()
    out=[]
    for i,s in enumerate(SEEDS):
        u,v,k=address(s)
        C,L=learn(src[ids[:,:,i]],u,v)
        offsets=[np.random.default_rng(s+j+34500).uniform(-.5,.5,D).astype(np.float32)
                 for j in [0,40000]]
        out.append((C,L,stim(ref,ack,u,v,k),stim(live,ack,u,v,k),offsets))
    return out


def predict(bank,mode='both',tau=.42):
    groups=[]
    for C,L,ref,live,offset in bank:
        traces=[]
        for sample,init in [(ref,0),(live,0),(live,1)]:
            c,l,q=sample
            u=((C[:,:,None,:]+c) if mode!='sequence' else 0)
            v=((L[:,:,None,:]+l) if mode!='binding' else 0)
            if mode=='stamp':
                # Deliberately blind to ALL new information, including the
                # current question. A diagnostic for an overly easy metric.
                u,v,q=C[:,:,None,:],L[:,:,None,:],np.zeros_like(q)
            a=q+offset[init]+(u+v)*np.float32(1/np.sqrt(122.))
            traces.append((a>tau).astype(np.int8)-(a< -tau).astype(np.int8))
        groups.append(traces)
    return [np.stack(x,1) for x in zip(*groups)]


def describe(snap,d):
    a,b,c=[x[...,:d] for x in snap]
    y=c.reshape(2,5,2,2,32,2,d)
    return dict(active=float((y!=0).mean()),prompt=float((y[...,0,:]!=y[...,1,:]).mean()),
                topic=float((y!=np.roll(y,1,axis=4)).mean()),
                order=analyze(a,b,c,'order'),pair=analyze(a,b,c,'pair'))


def main(out):
    bank=make_signals()
    result={}
    for mode in ['both','sequence','binding','stamp']:
        snap=predict(bank,mode)
        for d in (WIDTHS if mode=='both' else (127,1024)):
            x=describe(snap,d)
            result[f'{mode}{d}']=x
            print(mode,d,*[round(100*r,2) for r in [x['active'],x['topic'],x['prompt']] +
                  [x[axis][m]['rate'] for axis in ('order','pair') for m in ('matched','cross')]])
            if mode=='sequence':
                assert x['pair']['matched']['rate']==.5
            if mode=='binding':
                assert x['order']['matched']['rate']==.5
            if mode=='stamp':
                assert x['prompt']==x['topic']==0
    dest=out/'sketch.json'
    if dest.exists():
        assert json.loads(dest.read_text())==result
    else:
        write(dest,result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args().out)
