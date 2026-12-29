"""Evaluate while keeping teacher inputs out of the online inference path."""
from model import ROOT, OUT, N, SEEDS, load, distances, t, unit, learn_one
from train import VARIANTS
from mixed import EXTRA
from material import Data, save, extras, OK, FILL, CHANGE, np
from score import doubled, metrics, mean_rows

B=2*len(SEEDS)


def avg(x):
    return x.double().mean().item()


def stats(a):
    # Quantized vectors, no smoothing. Check separately per seed and person.
    return dict(unique=[len(v.unique(dim=0)) for v in a],
                constant_cells=(a.var(1,unbiased=False)==0).sum(1).tolist(),
                active=avg(a!=0),zero_images=int((a==0).all(2).sum()),
                mean_std=avg(a.std(1,unbiased=False)))


def start(d,mode,online=False):
    net=load(OUT/(mode+'.pt'))
    turns=doubled(d.code[:,:80])
    h=net.blank()
    records=[]
    with t.no_grad():
        for j in range(80):
            x,y=turns[:,j:j+1].unbind(2)
            z,p,c=net.query(h,x)
            records.append((h,z,p,c))
            if online and j>=60:
                h,_=learn_one(net,h,x,y)
            else:
                h=net.online.observed(z,y)
    all_h,z,p,c=[t.cat(col,1) for col in zip(*records)]
    ix=d.spans['dev']
    cut,rows,_=metrics(d,ix,distances(c[:,ix],d.keys))
    return net,h,cut,mean_rows(rows)


def predictions(net,d,h,x,z,p,ix):
    """Condition all alternatives on exactly the same past AND question.
    Only the actual reply changes, never the state prefix or the target weights.
    """
    y=doubled(d.code[:,ix,1])
    target=net.target(h,x,y)
    def sim(query,other):
        return (unit(query)*unit(other)).sum(-1)
    results={}
    pos=doubled(d.gold[:,ix]).any(-1)
    valid=[]
    negatives=[]
    for shift in range(1,len(ix)):
        other=y.roll(shift,1)
        negatives.append(net.target(h,x,other))
        valid.append((y!=other).any(-1))
    alternatives=t.stack(negatives,2)
    valid=t.stack(valid,2)
    across=y[t.arange(B)^1]
    hard=net.target(h,x,across)
    ok=pos & (across!=y).any(-1)
    def compare(gap):
        return dict(pairs=gap.numel(),wins=avg(gap>1e-6),ties=avg(gap.abs()<=1e-6),
                    half_tie=avg((gap>1e-6).double()+.5*(gap.abs()<=1e-6).double()),
                    margin=avg(gap))
    for name,q in [('predict',p),('copy_current',z),('copy_input',x)]:
        correct=sim(q,target)
        gap=(correct.unsqueeze(2)-sim(q.unsqueeze(2),alternatives))[valid]
        results[name]=dict(cos=avg(correct),others=compare(gap),
                           swap_answer=compare((correct-sim(q,hard))[ok]))
    return dict(test=results,diversity=dict(current=stats(z),predicted=stats(p),teacher=stats(target)),
                target_changed=avg((alternatives!=target.unsqueeze(2)).float().mean(-1)[valid]),
                prediction_changed=avg(z!=p))


def official(d,mode,online):
    net,h,cut,dev=start(d,mode,online)
    ix=d.spans['test']
    with t.no_grad():
        x=doubled(d.code[:,ix,0])
        past=h.expand(-1,len(ix),-1)
        z,p,c=net.query(past,x)
        probes={'normal':c,'reset':net.query(t.zeros_like(past),x)[2],
                'bypass':net.memory(z),'swap':net.query(past[t.arange(B)^1],x)[2],
                'zero_pred':net.memory(t.zeros_like(p))}
        rows={}
        for name,code in probes.items():
            _,m,res=metrics(d,ix,distances(code,d.keys),cut)
            rows[name]=mean_rows(m)
            if name=='normal':
                summary=dict(dev=dev,cut=cut,per_seed=m)
                raw=dict(scores=res['scores'],state=h,predicted=p,code=c,query=z)
        # Teacher sees test responses only after all candidate decisions.
        summary.update(memory=rows,forecast=predictions(net,d,past,x,z,p,ix))
    return net,h,summary,raw


def outcome(g):
    # gap = score for the intended item minus score for the alternative.
    assert g.shape[0]==2
    good=g>1e-6
    bad=g< -1e-6
    return dict(branches=g.numel(),single=avg(good),n=g[0].numel(),both=int(good.all(0).sum()),
                reverse=int(bad.all(0).sum()),ties=int((g.abs()<=1e-6).sum()),delta=avg(g))


def base_probes(net,h,d):
    vocab=extras(d)
    results=[]
    for probe,old,new in CHANGE:
        ids=doubled(d.gold[:,[{81:85,82:89}[probe],probe-1]].float().argmax(-1))
        q=doubled(d.code[:,probe-1:probe,0])
        xx=[doubled(t.stack([vocab[s] for s in row]))[:,None] for row in (old,new)]
        both=[]
        for first in (0,1):
            cur=h.clone()
            for msg in (xx[first],xx[1-first]):
                cur=net.observe(cur,msg,vocab[OK].expand_as(msg))
            gaps=[]
            for delay in range(9):
                key=net.query(cur,q)[2]
                s=distances(key,d.keys)[:,0].gather(1,ids)
                gaps.append(s[:,1-first]-s[:,first])
                if delay<len(FILL):
                    a,b=FILL[delay]
                    cur=net.observe(cur,vocab[a].expand_as(cur),vocab[b].expand_as(cur))
            both.append(t.stack(gaps))
        results.append(t.stack(both))
    g=t.cat(results,-1)
    return [outcome(g[:,i]) for i in range(g.size(1))]


def assess():
    d=Data()
    result={}; evidence={}
    for mode in (*VARIANTS,*EXTRA,'online','mixed_online'):
        base={'online':'full','mixed_online':'mixed'}.get(mode,mode)
        net,h,r,raw=official(d,base,mode!=base)
        with t.no_grad():
            r['old_reversal']=base_probes(net,h,d)
        result[mode]=r
        evidence.update({mode+'_'+k:v.numpy() for k,v in raw.items()})
        m=r['memory']; f=r['forecast']['test']
        print(mode,*(round(m[a]['r1'],3) for a in ('normal','reset','bypass')),
              'true/copy',*(round(f[a]['others']['half_tie'],3) for a in ('predict','copy_current')),
              'old',r['old_reversal'][0]['both'])
    save('assessment.json',result)
    np.savez_compressed(OUT/'evidence.npz',**evidence)


if __name__=='__main__':
    assess()
