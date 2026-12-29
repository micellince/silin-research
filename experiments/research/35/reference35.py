"""Adapt an individual reference using other, previously unlabelled topics only."""
from deviation35 import (
    bank, held_inputs, data, project, Route, Routing, Dual, DifferenceHead, normalize, quant,
    np,t,ROOT,OUT,SEEDS,Path,json,save,save_ev,OUTPUT,contrast,pack,unpack
)
import argparse
FOLDER=OUT/'reference'
TAGS=('ctx','flat','float_both')
NAMES=('old','zero','one','four','sixteen','all_tight','all_calm')
DRAWS=32

def new_questions(fold,seed):
    tests=held_inputs(fold,seed)[16:]
    reserved=np.unique((tests-72)//2)
    pool=np.setdiff1d(np.arange(24),reserved)
    rng=np.random.default_rng(135732+seed+fold*1011)
    matrix=np.stack([rng.permutation(pool) for _ in range(DRAWS)])
    toss=rng.integers(0,2,size=matrix.shape)
    q=72+2*matrix+toss
    assert len(pool)==16 and not set(tests)&set(q.flatten())
    assert all(len(np.unique((row-72)//2))==16 for row in q)
    return q,tests

class Reference:
    """A mean of past questions alone. Only a vector and count per individual."""
    def __init__(self,example):
        self.n=0
        self.center=t.zeros_like(example)
    def see(self,key):
        self.n+=1
        self.center+=(key-self.center)/self.n

@t.no_grad()
def one(tag,seed,fold,z):
    q,y,_,dest,_=data(fold,seed)
    spec=Route(context=256 if tag=='ctx' else 0,paired=False)
    net=Dual(Routing(spec,seed),4)
    code=project(z,spec,seed)
    isfloat=tag=='float_both'
    values=z if isfloat else net.c.content(code)
    mem=DifferenceHead(4,512 if isfloat else 1024,values.shape[1])
    def key(ids):
        if isfloat: return z[ids].expand(4,-1,-1)
        return normalize(net.predict(code[ids].expand(4,-1,-1)).key)
    for x,r in zip(q,y.T):
        mem.observe(key([x]),values[r[:,None]])
        net.observe(code[x].expand(4,1,-1),code[r[:,None]],learn=False)
    # A new source is observed first. There are no replies or labels.
    raw,tests=new_questions(fold,seed)
    inputs=key(raw.reshape(-1)).reshape(4,DRAWS,16,-1)
    base=mem.mu.expand(4,DRAWS,-1)
    centers=[base,t.zeros_like(base)]
    ref=Reference(base)
    for i in range(16):
        ref.see(inputs[:,:,i])
        if i in (0,3,15):
            assert t.allclose(ref.center,inputs[:,:,:i+1].mean(2),atol=1.e-6)
            centers.append(ref.center.clone())
    for offset in (0,1):
        a=key((raw[0]//2)*2+offset)
        centers.append(a.mean(1,keepdim=True).expand_as(base))
    # None of the test items were available to the reference above.
    p=key(tests)
    result=[]
    for center in centers:
        delta=p[:,None]-center[:,:,None]
        signal=delta.flatten(1,2)@mem.cov
        if not isfloat: signal=quant(signal)
        readings=[contrast(v,values[dest]) for v in signal.split(16,dim=1)]
        result.append(np.stack(readings))
    return np.stack(result)

def stats(margin):
    # seeds x folds x draws x four histories x eight topics x two conditions.
    assert margin.shape==(5,3,32,4,8,2)
    s=margin[:,:,:,:2]*np.array([[1,-1],[-1,1]])[:,None,:]
    ok=s>1.e-6
    four=ok.all((3,5))
    return dict(four=float(four.mean()),single=float(ok.mean()),
                interaction=float((s.mean((3,5))>1.e-6).mean()),
                tight=float(ok[...,0].all(3).mean()),calm=float(ok[...,1].all(3).mean()),
                by_draw=np.quantile(four.mean((0,1,3)),[.05,.50,.95]).tolist())

def suite(folder,verify):
    folder.mkdir(exist_ok=True,parents=True)
    _,z=bank()
    report={}
    for tag in TAGS:
        if not verify:
            raw=np.stack([one(tag,s,f,z) for s in SEEDS for f in range(3)])
            raw=raw.reshape(5,3,*raw.shape[1:])
            save_ev(folder,tag,dict(margin=raw))
        with np.load(folder/(tag+'.npz')) as h: raw=h['margin']
        with np.load(OUTPUT/(tag+'.npz')) as h:
            expected=h['margins'][:,:,0,2 if tag=='float_both' else 1,1]
        assert np.allclose(raw[:,:,0,0],expected,atol=1e-6,rtol=0)
        report[tag]={k:stats(raw[:,:,i]) for i,k in enumerate(NAMES)}
        for name,x in report[tag].items():
            print(tag,name,*[round(x[k]*100,2) for k in ('four','tight','calm','interaction')])
    save(folder/'scores.json',report)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--out',type=Path,default=FOLDER)
    args=ap.parse_args()
    suite(args.out,args.verify)
