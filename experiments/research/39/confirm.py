"""Map-paired followup on a separate, contiguous set of 32,768 maps."""
from collections import Counter
from pathlib import Path
from math import comb
import json
import numpy as np
root=Path(__file__).resolve().parent/'results'
def load(k):return [json.loads(s) for s in (root/(k+'.jsonl')).read_text().splitlines()]
def stats(rows):
    late=[r for r in rows if r['route'] and r['route']>45]
    assert len(late)==sum('first' in r for r in rows)
    f=[v['first'] for v in late]
    pg=[r for r in late if 'P' in [r['first']['to'],r['first']['from']] and r['first']['from']!=r['first']['to']]
    a=sum(r['first']['to']=='P' for r in pg)
    b=len(pg)-a
    # Exact two-sided binomial test in the conditional subset. Does not test gambling motivation.
    p=min(1,2*sum(comb(a+b,k) for k in range(min(a,b)+1))/2**(a+b))
    q=[r['first'] for r in pg if r['first']['length']==45]
    pair=[(r['seenHits'],r['offHits']) for r in q]
    signed=lambda x:[sum(j<0 for j in x),sum(j==0 for j in x),sum(j>0 for j in x)]
    alias=lambda x:dict(sorted(Counter(x).items()))
    # Descriptive followup. In late pairs the history until divergence was identical.
    # Eating is counted until age 350, not restricted to 45 ticks from the fork.
    def later(g):
        return signed([r['early']['eaten']-r['hidden']['eaten'] for r in g])
    indirect={'allLate':later(late),'firstPurple':later(pg),
       'firstNotPurple':later([r for r in late if 'P' not in [r['first']['from'],r['first']['to']]]),
       'firstSleep':later([r for r in late if 'Z' in [r['first']['from'],r['first']['to']]]),
       'firstStable':later([r for r in late if 'G' in [r['first']['from'],r['first']['to']]])}
    assert all(x==a+b for x,a,b in zip(indirect['allLate'],indirect['firstPurple'],indirect['firstNotPurple']))
    # R.choose can sample the very same forward move when staying wins.
    # A distinct ranking can therefore leave all actions, contacts and body records identical.
    same_paths=[r for r in rows if r['route'] is None]
    for r in same_paths:
        assert r['act'] is None
        for k in r['early']:
            if k!='intent':assert r['early'][k]==r['hidden'][k]
    scored_only=[r['id'] for r in same_paths if r['early']['intent']!=r['hidden']['intent']]
    totals={'sameRouteDifferentScoredCounts':scored_only,'laterPurpleCounts':indirect,'birth':len(rows),'by45':sum(r['route']!=None and r['route']<=45 for r in rows),
      'noFork':sum(not r['route'] for r in rows),'late':len(late),'firstPurple':len(pg),
      'in':a,'out':b,'pEqualConditional':p,'firstPhysical':sum(x['actNow'] for x in f),
      'firstPurplePhysical':sum(r['first']['actNow'] for r in pg),
      'firstPurpleDual':sum(r['first']['dual'] for r in pg),
      'firstPurpleSwap':sum({r['first']['from'],r['first']['to']}=={'P','G'} for r in pg),
      'latePairs':alias(x['from']+'>'+x['to'] for x in f),
      'topPairsForPurple':alias(r['first']['otherTop']+'>'+r['first']['top'] for r in pg),
      'firstPurpleWindows':len(q),
      'samePurpleAtSameTime':sum(bool(x and y and x[0]==y[0]) for x,y in pair),
      'lateSleep':sum('Z' in [v['from'],v['to']] for v in f),
      'lateSleepIn':sum(v['to']=='Z' for v in f),
      'oppositeFirstDose':sum(bool(x and y and x[0][1]==y[0][1] and x[0][2]!=y[0][2]) for x,y in pair),
      'samePurpleAtAnyTime':sum(bool(x and y and x[0][1]==y[0][1]) for x,y in pair),
      'countChanges':signed([len(x)-len(y) for x,y in pair]),
      'purpleMaps':[r['id'] for r in pg]}
    assert totals['by45']+totals['noFork']+len(late)==len(rows)
    keys=['n','both','bp','bg','pick','intent','eaten','food','sleep','dist']
    z=np.array([[[r[k][m] for m in keys] for k in ['early','hidden']] for r in rows],dtype=float)
    n=len(rows)
    def changes(v):
        both,bp,bg=(v[...,keys.index(k)] for k in ('both','bp','bg'))
        rates=np.stack((100*bp/both,100*bg/both,100*bp/(bp+bg)),axis=-1)
        rates=np.concatenate((v/n,rates),axis=-1)
        return rates[...,0,:]-rates[...,1,:]
    rng=np.random.default_rng(390729)
    sums=z.sum(axis=0)
    q=changes(sums)
    assert np.all(z[...,1]>=z[...,2]+z[...,3])
    totals['sums']={k:dict(zip(keys,map(int,sums[i]))) for i,k in enumerate(['early','hidden'])}
    sam=[]
    for _ in range(50):
        im=rng.multinomial(n,np.full(n,1/n),size=80).astype(float)
        sam.append(changes(np.einsum('ij,jkl->ikl',im,z,optimize=False)))
    lo,hi=np.quantile(np.vstack(sam),[.025,.975],axis=0)
    totals['rates']={k:[round(float(t[i]),8) for t in (q,lo,hi)] for i,k in enumerate(keys+['dualPurple','dualGood','withFoodTarget'])}
    totals['directions']={k:signed([r['early'][k]-r['hidden'][k] for r in rows]) for k in keys}
    return totals
if __name__=='__main__':
    raw=load('repeat')
    assert [x['id'] for x in raw]==list(range(20001,52769))
    result=stats([r for r in raw if r['birth']])
    (root/'repeat-summary.json').write_text(json.dumps(dict(maps=len(raw),**result),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in result.items() if k not in ['purpleMaps','directions','sums','rates']})
    print({k:result['rates'][k] for k in ['dualPurple','withFoodTarget','pick','eaten','sleep']})
