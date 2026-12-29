"""Post-hoc test with only two writes, then one lower-rate replay of all writes."""
from dataclasses import replace
from experiment import (ROOT, SEEDS, PROBES, ASK, OPEN, FILL_Q, FILL_A, build,
                        np, t, inputs, design, probe, store)

TAGS=('dual','half','all_ctx')


def two_writes(tag,seed,z,gap):
    n=len(ASK)
    net=build(tag,seed,n)
    x=z[ASK,None]
    def enter(slot):
        net.m.zero_()
        def advance(q,r):
            net.observe(z[q].expand(n,1,-1),z[r].expand(n,1,-1),learn=False)
        advance(OPEN,281+slot)
        if gap: advance(FILL_Q,FILL_A)
        return net.predict(x)
    k,r=[],[]
    for slot in (0,1):
        k.append(t.nn.functional.normalize(enter(slot).key,dim=-1))
        y=z[220+ASK+slot,None]
        r.append(net.c.content(y))
        net.observe(x,y)
    c=(k[0]*k[1]).sum(-1,keepdim=True)
    a=net.spec.eta
    theory=[a*((1-a*c*c)*r[0]+c*r[1]),a*((1-a)*c*r[0]+r[1])]
    error=t.stack([(enter(i).drive-p).abs().amax((1,2)) for i,p in enumerate(theory)])
    assert error.max().item()<2e-5
    return c.flatten().numpy(),error.numpy()


def replay(tag,seed,z,mode,rate):
    history,perm=design(seed)
    net=build(tag,seed,4)
    net.spec=net.c.spec=replace(net.spec,eta=rate)
    for step in history.reshape(4,40,3).transpose(1,2,0):
        q,c,r=step
        net.m.zero_()
        net.observe(z[OPEN].expand(4,1,-1),z[281+c,None])
        if mode=='gap': net.observe(z[FILL_Q].expand(4,1,-1),z[FILL_A].expand(4,1,-1))
        net.observe(z[q,None],z[220+r,None])
    return probe(net,z,0,perm)[0]


@t.no_grad()
def run():
    bank=inputs()
    codes=[bank.project(s,1024,wide=True) for s in SEEDS]
    for tag in TAGS:
        results=dict(eta=np.array([.85,.20]),probes=PROBES)
        with np.load(ROOT/'evidence'/(tag+'.npz')) as base:
            for mode in ('direct','gap'):
                orig=base[mode][:,0]
                cs,errors,scores=[],[],[]
                for i,(seed,z) in enumerate(zip(SEEDS,codes)):
                    c,e=two_writes(tag,seed,z,mode=='gap')
                    assert np.array_equal(replay(tag,seed,z,mode,.85),orig[i])
                    scores.append(replay(tag,seed,z,mode,.20))
                    cs.append(c)
                    errors.append(e)
                results[mode+'_cos']=np.stack(cs)
                results[mode+'_error']=np.stack(errors)
                results[mode+'_lower']=np.stack(scores)
        store(ROOT/'evidence'/('isolate_'+tag+'.npz'),results)
        print(tag,'two writes and replay checked',flush=True)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    run()
