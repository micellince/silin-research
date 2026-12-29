"""Paired 2x2 order/association experiment. Every job is isolated in a process."""
import time, random, argparse
from contextlib import contextmanager
from functools import lru_cache
from code34 import (OUT, HERE, t, np, b, json, write, SEEDS, lock, values, designs, Path)
import model

CASES = ['g9_42','g16_42','g32_42','g64_42','g32_30','g64_30','g32_54','g64_54',
         'r32_42','r64_42','off32_42']


@lru_cache(None)
def random_graph(n):
    """Swap sources of directed edges. Preserve self, fan-in/out, masks and weight slots."""
    a=b.indices(n).numpy()
    graph=a.tolist()
    used=[set(row) for row in graph]
    slots=[(i,j) for i,row in enumerate(graph) for j,v in enumerate(row) if v and v!=i+1]
    rng=random.Random(34057+n)
    for _ in range(4):
        rng.shuffle(slots)
        for pos in range(0,len(slots)-1,2):
            (i,k),(j,l)=slots[pos:pos+2]
            x,y=graph[i][k],graph[j][l]
            if x in used[j] or y in used[i]:
                continue
            graph[i][k],graph[j][l]=y,x
            used[i].remove(x)
            used[i].add(y)
            used[j].remove(y)
            used[j].add(x)
    g=np.array(graph)
    assert np.array_equal(np.bincount(a.ravel()),np.bincount(g.ravel()))
    assert np.array_equal(g==0,a==0)
    assert np.array_equal(g[:,12],np.arange(1,n*n+1))
    assert all(len(set(row)-{0})==np.count_nonzero(row) for row in graph)
    return t.from_numpy(g)


@contextmanager
def circuit(tau):
    # Both b.Online.current and model.StateEncoder.observed/Predictor.forward
    # call symbol(). Leave lab.tri and all external projections untouched.
    old=(b.symbol,model.symbol)
    def sym(x):
        hard=(x>tau).float()-(x< -tau).float()
        if not t.is_grad_enabled():
            return hard
        z=x.clamp(-1.4,1.4)
        return hard.detach()+(z-z.detach())
    try:
        b.symbol=model.symbol=sym
        yield
    finally:
        b.symbol,model.symbol=old


def prepare(n,kind,offset):
    try:
        b.SEEDS=tuple(s+offset for s in SEEDS)
        net=b.Box(n)
    finally:
        b.SEEDS=SEEDS
    if kind=='r':
        adj=random_graph(n)
        for m in net.modules():
            if isinstance(m,b.Grid):
                m.idx.copy_(adj)
    if kind=='off':
        # Remove the effect of prior turns in BOTH online and teacher.
        # Keep the within-turn answer in the target. Do not change Adam batches.
        for m in (net.online,net.teacher):
            original=m.current
            m.current=lambda h,x,fn=original: fn(t.zeros_like(h),x)
    assert all(t.equal(p[::2],p[1::2]) for p in net.parameters())
    return net


def pack(x):
    assert x.dtype==np.int8 and x.min()>=-1 and x.max()<=1
    return np.packbits(np.stack([x<0,x>0],0),axis=-1)


def unpack(packed,n):
    neg,pos=np.unpackbits(packed,axis=-1,count=n*n).astype(np.int8)
    assert not (neg*pos).any()
    return pos-neg


def run(case,out):
    assert lock()==json.loads((out/'inputs.json').read_text())
    target=out/(case+'.npz')
    if target.exists():
        raise FileExistsError('Use an empty output directory.')
    a,h=case.split('_')
    kind=a.rstrip('0123456789')
    n=int(a[len(kind):])
    tau=int(h)/100.
    start=time.monotonic()
    hist,ref,live,ack,fill=values(n)
    codes=[]; logs=[]
    with circuit(tau):
        for batch,offset in enumerate([0,40000]):
            for p in (0,1):
                net=prepare(n,kind,offset)
                if not p:
                    with t.no_grad():
                        pre=net.predict(net.blank(),live[:,:,2])
                        assert t.equal(pre[::2],pre[1::2])
                log=b.fit(net,hist[p])
                logs.append(log)
                net.requires_grad_(False).eval()
                # Use exactly the same two new statements before a probe in
                # every arm. Restore the normal test circuit for the ablation.
                if kind=='off':
                    for m in (net.online,net.teacher):
                        del m.current
                samples=[]
                for series in ((ref,live) if batch==0 else (live,)):
                    snapshots=b.probes(net,net.blank(),series,ack,fill)[0]
                    assert snapshots.shape==(10,128,n*n)
                    samples.append(pack(snapshots))
                codes.append(samples)
                print(case,'init',batch,'pairing',p,'seconds',round(time.monotonic()-start,1),flush=True)
    # Stored arrays are [sign, pairing, paired order, view, packed site].
    tr=dict(ref=np.stack([codes[i][0] for i in (0,1)],1),
            live=np.stack([codes[i][1] for i in (0,1)],1),
            new=np.stack([codes[i][0] for i in (2,3)],1))
    tr['adj']=net.online.sense.idx.numpy().astype(np.int16)
    tr['loss']=np.asarray(logs)
    tr['ids']=designs().astype(np.int16)
    tr['n']=n
    tr['tau']=tau
    tr['effective_parameters']=int((tr['adj']!=0).sum())*5+2*n*n+2
    temp=out/(case+'.part')
    with temp.open('xb') as f:
        np.savez_compressed(f,**tr)
    temp.rename(target)
    print(case,'done',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('cases',nargs='*')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.seal:
        with (args.out/'inputs.json').open('x') as f:
            json.dump(lock(),f,indent=2)
    for item in args.cases:
        if item not in CASES:
            parser.error(item)
        run(item,args.out)
