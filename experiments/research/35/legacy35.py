"""Counterfactual probes through the unmodified 33/34 baseline, no decoder."""
from corpus35 import ROOT,R,Bank,np,t,pack,SEEDS,OUT,histories
import sys, time, argparse
from pathlib import Path
sys.path.insert(0,str(R/'33'))
import box33 as box

@t.no_grad()
def snap(net,q):
    return t.cat([net.predict(net.blank(),x) for x in q.split(32,dim=1)],1).to(t.int8).numpy()

def run(side,out):
    out.mkdir(parents=True,exist_ok=True)
    dest=out/f'old{side}.npz'
    assert not dest.exists()
    bank=Bank()
    codes=t.stack([bank.project(s,side**2) for s in SEEDS])
    # Identical 33 entry projection to within exact ternary symbols.
    w=box.fixed(SEEDS,33000,81,side**2)
    assert t.equal(codes,box.tri(t.bmm(box.unit(bank.narrow).expand(10,-1,-1),w.mT))[::2])
    assert tuple(SEEDS)==tuple(box.SEEDS)
    histories_id=np.stack([histories(s)[0] for s in SEEDS])
    hist=t.tensor(histories_id)
    idx=t.arange(5)[:,None,None]
    material=t.stack([codes[idx,hist[...,0]], codes[idx,220+hist[...,1]]],-2)
    test=codes[:,:220].repeat_interleave(2,dim=0)
    rows=[]
    started=time.perf_counter()
    for ix in range(0,61,2):
        ids=[ix,(ix+1)%61]
        net=box.Box(side)
        batch=material[:,ids].reshape(10,60,2,-1)
        box.fit(net,batch)
        net.requires_grad_(False).eval()
        y=snap(net,test).reshape(5,2,220,-1)
        if ix==60: assert np.array_equal(y[:,1],rows[0][:,0])
        rows.append(y)
        if ix%10==0: print('old',side,ix,round(time.perf_counter()-started,2),flush=True)
    traces=np.concatenate(rows,axis=1)[:,:61]
    with dest.open('xb') as f:
        np.savez_compressed(f,A=pack(traces),width=side*side,seeds=SEEDS)
    print('done',dest,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('side',type=int,choices=(32,64))
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    run(args.side,args.out)
