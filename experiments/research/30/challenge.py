"""Matched histories with fixed candidate ordering. No new question or answer in fit."""
from assess import start, outcome, avg, VARIANTS, EXTRA
from model import ROOT, OUT, load, learn_one, t, unit, N, SEEDS
from material import Data, held_material, extras, OK, FILL, save, json, np, fingerprint

TESTS=(*VARIANTS,*EXTRA,'online','mixed_online','birth','mixed_birth')
LAGS=(0,1,4,8)


def manifest():
    files=[ROOT/x for x in ('PLAN.md','model.py','material.py','train.py','mixed.py',
                             'assess.py','challenge.py','school.npz','heldout.json')]
    files += [OUT/(x+'.pt') for x in (*VARIANTS,*EXTRA,'birth','mixed_birth')]
    files += [ROOT.parent/'28'/p for p in ('lab.py','network.py','corpus.py','score.py',
                                            'probes.py','results/encoded.npz')]
    files += [ROOT.parent/'29'/'probe_inputs.npz']
    return fingerprint(files)


def check_lock():
    assert manifest()==json.loads((OUT/'lock.json').read_text()), 'Frozen inputs changed'


def initial(d,mode):
    if mode.endswith('birth'):
        net=load(OUT/(mode+'.pt'))
        return net,net.blank(),False
    base={'online':'full','mixed_online':'mixed'}.get(mode,mode)
    net,h,_,_=start(d,base,base!=mode)
    return net,h,base!=mode


def probe(net,h,online,items,extra):
    # Tensor order [person & seed, order, topic, message]. Keep choice 0
    # in position 0 in BOTH branches. Answers are used only after scoring.
    b=len(net.seeds)
    n=len(items)
    idx=t.arange(b).repeat_interleave(2*n)
    clones=net.subset(idx.tolist()) # independent copies for online gradients
    cur=h[idx]
    fact=items[:,:2]
    x=t.stack((fact,fact.flip(1))).repeat(b,1,1,1).reshape(-1,2,N)
    question=items[:,2:].repeat(2*b,1,1)
    keys=unit(fact.repeat(2*b,1,1))
    for i in range(2):
        u=x[:,i:i+1]
        reply=extra[OK].expand_as(u)
        if online:
            cur,_=learn_one(clones,cur,u,reply)
        else:
            with t.no_grad():
                cur=clones.observe(cur,u,reply)
    # First question targets the last statement, second the initial one.
    # A strict tie is never credited as choosing the intended record.
    sign=t.tensor([[1,-1],[-1,1]])[None,:,None,:]
    results={}; scores={}
    with t.no_grad():
        for delay in range(max(LAGS)+1):
            if delay in LAGS:
                for reset in ((False,True) if not delay else (False,)):
                    branch='clear' if reset else str(delay)
                    past=(t.zeros_like(cur) if reset else cur).expand(-1,2,-1)
                    _,pred,c=clones.query(past,question)
                    raw=t.bmm(unit(c),keys.mT).reshape(b,2,n,2,2)
                    scores[branch]=raw
                    gap=(raw[...,1]-raw[...,0])*sign
                    correct=gap>1e-6
                    results[branch]=dict(
                        now=outcome(gap[:,:,:,0].transpose(0,1)),
                        first=outcome(gap[:,:,:,1].transpose(0,1)),
                        all4=int(correct.all(1).all(-1).sum()),
                        count=b*n,
                        topic_success=correct.all(1).all(-1).sum(0).tolist(),
                        order_state_change=avg(past.reshape(b,2,n,2,N).diff(dim=1)!=0),
                        order_pred_change=avg(pred.reshape(b,2,n,2,N).diff(dim=1)!=0))
                    if not online and reset:
                        assert t.equal(raw[:,0],raw[:,1])
                        assert results[branch]['all4']==0
            if delay<len(FILL):
                u,v=FILL[delay]
                cur=clones.observe(cur,extra[u].expand_as(cur),extra[v].expand_as(cur))
    return results,scores


def challenge():
    check_lock()
    d=Data()
    items=held_material(d)
    meta=dict(zero=int((items==0).all(-1).sum()),same_choices=int((items[:,0]==items[:,1]).all(-1).sum()),
              same_questions=int((items[:,2]==items[:,3]).all(-1).sum()))
    scores={};results={}
    for mode in TESTS:
        result,raw=probe(*initial(d,mode),items,extras(d))
        results[mode]=result
        scores.update({mode+'_'+k:v.numpy() for k,v in raw.items()})
        z=result['0']
        print(mode,'now first all4 of',z['now']['both'],z['first']['both'],z['all4'],z['count'],
              'delayed',*[result[str(i)]['now']['both'] for i in LAGS[1:]],flush=True)
    save('challenge.json',dict(meta=meta,runs=results))
    np.savez_compressed(OUT/'challenge_scores.npz',**scores)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--lock']:
        with (OUT/'lock.json').open('x') as f:
            json.dump(manifest(),f,indent=2)
    else:
        challenge()
