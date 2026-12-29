"""Locked 32-topic order test. Candidate identity and order are constant."""
from experiment import (HERE,OUT,Data,SEEDS,STARTS,GROUPS,B,AXES,encode,input_code,
                        frozen,save,avg,np,t,unit,digest,json)
from lab import Encoder
from probes import FILL
import sys

LAGS=(0,1,4,8)
NEW_SHA='35d7e7352366f8105f0f2b5faa6963aaafa03371b327d0f20b5f82ef0cddee1f'
def inputs():
    prior=HERE.parent
    files=[HERE/p for p in ('experiment.py','growth.py','trial.py','PLAN.md','new31.json')]
    files+=[prior/'28'/p for p in ('lab.py','score.py','network.py','probes.py','corpus.py','results/encoded.npz')]
    files+=[prior/'30'/p for p in ('train.py','material.py','model.py','results/birth.pt',
                                   'results/mixed_birth.pt','results/projection.pt')]
    files+=[OUT/(base+'_'+name+'.pt') for base in STARTS for name in (*GROUPS,'fork')]
    assert digest(HERE/'new31.json')==NEW_SHA
    return {str(p.relative_to(prior)):digest(p) for p in files}


def material():
    questions=json.loads((HERE/'new31.json').read_text())
    assert len(questions)==32 and all(len(q['choices'])==2 and q['now']!=q['first'] for q in questions)
    queries=[[*q['choices'],q['now'],q['first']] for q in questions]
    texts=sorted(set(sum(queries,[])+['记下了。']+[s for row in FILL for s in row]))
    path=HERE/'fresh.npz'
    if not path.exists():
        enc=Encoder()
        np.savez_compressed(path,texts=texts,raw=np.stack([enc(x).numpy() for x in texts]))
    with np.load(path) as f:
        assert f['texts'].tolist()==texts
        v=dict(zip(texts,t.from_numpy(f['raw'])))
    return t.stack([t.stack([v[x] for x in row]) for row in queries]),v


def judge(s):
    # [seed/person, order, topic, now/first, choice]. Keep ties as failures.
    desired=t.tensor([[1.,-1.],[-1.,1.]])[None,:,None]
    gap=(s[...,1]-s[...,0])*desired
    positive=gap>1e-6
    both=positive.all(1)
    all4=both.all(-1)
    return dict(pairs=all4.numel(),both_now=int(both[:,:,0].sum()),
                both_first=int(both[:,:,1].sum()),all4=int(all4.sum()),
                inverted_now=int((gap[:,:,:,0]<-1e-6).all(1).sum()),
                one_now=avg(positive[:,:,:,0]),one_first=avg(positive[:,:,:,1]),
                one=avg(positive),ties=int((gap.abs()<=1e-6).sum()),
                seeds_all4=all4.reshape(len(SEEDS),-1).sum(-1).tolist(),
                topic_all4=all4.sum(0).tolist())


@t.no_grad()
def reverse(net,h,limited,raw,v):
    n=raw.size(0)
    transform=lambda data:input_code(data,net.side,limited)
    x=transform(raw)
    pair=encode(raw[:,:2],AXES,net.decoder_side)
    # Two statements in both orders, followed by identical acknowledgements.
    seq=t.cat([x[:,:2],x[:,:2].flip(1)],0)
    ack=transform(v['记下了。']).expand(B,2*n,-1)
    cur=h.expand(B,2*n,-1)
    for j in (0,1):
        cur=net.observe(cur,seq[None,:,j].expand(B,-1,-1),ack)
    q=x[:,2:].repeat(2,1,1).reshape(1,-1,net.n).expand(B,-1,-1)
    report={};scores={}
    for lag in range(max(LAGS)+1):
        if lag in LAGS:
            current,pred,code=net.query(cur.repeat_interleave(2,1),q)
            key=code.reshape(B,2,n,2,net.m)
            dot=(unit(key).unsqueeze(-2)*unit(pair)[None,None,:,None]).sum(-1)
            summary=judge(dot)
            after=cur.reshape(B,2,n,net.n)
            changes=(after[:,0]!=after[:,1])
            summary.update(different_histories=int(changes.any(-1).sum()),
                           mean_changed=avg(changes.sum(-1)),fraction_changed=avg(changes),
                           dead_input_pairs=int((x[:,0]==x[:,1]).all(-1).sum()),
                           key_collisions=int((pair[:,0]==pair[:,1]).all(-1).sum()))
            for stage,out in [('prediction',pred),('memory',code)]:
                a=out.reshape(B,2,n,2,-1)
                distinct=(a[:,0]!=a[:,1]).any(-1).all(-1)&(a[:,:,:,0]!=a[:,:,:,1]).any(-1).all(1)
                summary[stage+'_distinct']=int(distinct.sum())
                assert summary['all4']<=summary[stage+'_distinct']
            report[str(lag)]=summary
            scores[str(lag)]=dot.numpy()
            if lag==0:
                zero=net.query(t.zeros_like(q),q)[2].reshape_as(key)
                assert t.equal(zero[:,0],zero[:,1])
                assert judge((unit(zero).unsqueeze(-2)*unit(pair)[None,None,:,None]).sum(-1))['all4']==0
        if lag<len(FILL):
            a,b=FILL[lag]
            cur=net.observe(cur,transform(v[a]).expand_as(cur),transform(v[b]).expand_as(cur))
    return report,scores


def run():
    assert inputs()==json.loads((OUT/'lock.json').read_text())
    raw,v=material()
    d=Data()
    scores={};results={}
    for start in STARTS:
        results[start]={}
        for group in GROUPS:
            net,h,_,_=frozen(d,start,group)
            report,mat=reverse(net,h,GROUPS[group][1],raw,v)
            results[start][group]=report
            scores.update({start+'_'+group+'_'+lag:a for lag,a in mat.items()})
            r=report['0']
            print(start,group,r['both_now'],r['both_first'],r['all4'],round(r['one'],4),
                  '8later',report['8']['different_histories'],report['8']['all4'])
    save('new.json',results)
    np.savez_compressed(OUT/'new_scores.npz',**scores)


if __name__=='__main__':
    if '--lock' in sys.argv:
        frozen_inputs=inputs()
        with (OUT/'lock.json').open('x') as f:
            json.dump(frozen_inputs,f,indent=2)
    else:
        run()
