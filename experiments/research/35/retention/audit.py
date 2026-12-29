"""Merge old 21-world delta evidence with RLS, re-score, and verify controls."""
import csv,io
from fit import (old,HERE,ROOT,R,json,digest,SEEDS,np,histories,MODELS,TAGS,CHECKS,
                 REF,conflicts,DEFAULT_RIDGE)
from corpus35 import NAMES

def verify(d):
    for path,sha in json.loads((HERE/'inputs.json').read_text())['files'].items():
        assert digest(R/path)==sha,path
    for key,expected in dict(tags=TAGS,models=MODELS,seeds=SEEDS,checks=CHECKS,
                             ridge=DEFAULT_RIDGE,reply_id=old.catalog()[1],
                             conflict_rows=conflicts(d['reply_id'])).items():
        assert np.array_equal(d[key],expected),key
    with np.load(REF,allow_pickle=False) as ref:
        for k in ('unique','reply_id','seeds'):
            assert np.array_equal(ref[k],d[k])
        assert list(ref['models'])==list(old.TAGS) and list(ref['reads'])==['warm','cold']
        assert list(ref['banks'])==['fixed','growing']
        origin=list(map(tuple,ref['keys']))
        cols=[origin.index((s,'learn' if n else 'base',str(n))) for s,n in CHECKS]
        assert np.array_equal(ref['ix'][:,:,cols,0,1,0],d['baseline'])
        assert np.array_equal(ref['new'][:,:,cols,0],d['new'][:2])
        for k in ('A','B','ix','gate','gap'):
            d[k]=np.concatenate((ref[k][:,:,cols,0],d[k]))
    assert d['A'].shape==d['B'].shape==(5,5,5,20,120)
    assert d['A'].max()<=1024 and d['B'].max()<=256
    assert d['ix'].shape==(5,5,5,2,21,120)
    assert d['gate'].shape==d['gap'].shape==(5,5,5,2,2,120)
    assert np.isfinite(d['gap']).all() and (d['gap'][d['gate']]>=.08).all()
    assert d['conflict'].shape==d['accepted'].shape==(5,5,5,60)
    assert d['new'].shape==(5,5,5,42)
    for k in ('new','conflict'):
        assert (d[k][:,:,0]==-2).all() and (d[k][:,:,1:]>=-1).all() and d[k].max()<187
    fixed,full=d['ix'][:,:,:,0],d['ix'][:,:,:,1]
    assert fixed.min()>=-1 and fixed.max()<60 and full.max()<187
    assert ((fixed==full)|(full>=60)|(full==-1)).all()
    assert np.array_equal(fixed[:,:,0],full[:,:,0])
    print('Delta baseline: old 120 probes and 42 external originals match long throughout.')

def pct(a):
    return round(float(np.mean(a))*100,6) if np.size(a) else ''

def emit(name,rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    out=HERE/name
    if out.exists(): assert f.getvalue()==out.read_text()
    else:
        with out.open('x') as file: file.write(f.getvalue())
    print(name,len(rows))

def locate(delta):
    top=delta==delta.max(-2,keepdims=True)
    return top[:,:,old.PAIR,np.arange(120)]/top.sum(-2)

def matched(d,truth):
    # Post hoc. Condition on the SAME seed-query pairs being right at zero.
    p=old.FOCUS
    picks=d['ix'][:,:,:,1][:,:,:,p[0],p[1]]
    ok=(picks==truth[None,:,None]).all(-2)[...,80:]
    rows=[]
    for grp in [(0,2),(2,4),(1,4),tuple(range(len(MODELS)))]:
        eligible=ok[list(grp),:,0].all(0)
        for m in grp:
            for n,j in [(200,[1,3]),(400,[2,4])]:
                x=ok[m][:,j]
                hits=x[np.broadcast_to(eligible[:,None],x.shape)]
                rows.append(dict(cohort='+'.join(MODELS[i] for i in grp),model=MODELS[m],
                    step=n,start=int(eligible.sum()),n=len(hits),hits=int(hits.sum()),kept=pct(hits)))
    emit('matched.csv',rows)

def report(d):
    truth=np.stack([histories(s)[1][:21] for s in SEEDS])[:,:,old.QUERIES%60]
    focus=old.FOCUS
    truth=truth[:,focus[0],focus[1]]
    assert np.all(truth[:,0]!=truth[:,1])
    unrelated=np.arange(20)[:,None]!=old.PAIR
    first=d['reply_id'][d['conflict_rows']]
    assert np.all(first[0]!=first[1])
    rows,novel=[],[]
    for m,tag in enumerate(MODELS):
        start=(d['ix'][m,:,0,0][:,focus[0],focus[1]]==truth).all(-2)[:,None]
        for n,j in [(0,[0]),(200,[1,3]),(400,[2,4])]:
            def get(k): return d[k][m][:,j]
            if n:
                pick=get('conflict')
                recent=pick==first[::-1]
                prior=pick==first
                assert not (recent & prior).any()
                unique=get('new')==d['reply_id'][d['unique']]
                novel.append(dict(model=tag,step=n,unique_hit=pct(unique),
                    recent=pct(recent),earlier=pct(prior),other=pct(~(recent|prior)),
                    tracks=pct(recent.all(1)),same=pct(pick[:,0]==pick[:,1]),
                    recent_gate=pct(recent & get('accepted'))))
            a,b=locate(get('A')),locate(get('B'))
            for i,bank in enumerate(old.BANKS):
                ix=get('ix')[:,:,i]
                target=ix[:,:,focus[0],focus[1]]
                hit=target==truth[:,None]
                both=hit.all(-2)
                gate=(hit & get('gate')[:,:,i]).all(-2)
                spill=((ix[:,:,1:]!=ix[:,:,:1]) & unrelated).sum(-2)/19
                if i==0: fixed=both
                assert not (both & ~fixed).any()
                for p,style in enumerate(NAMES):
                    s=slice(40*p,40*p+40)
                    original=np.broadcast_to(start[...,s],both[...,s].shape)
                    perseed=both[...,s].mean((1,2))
                    rows.append(dict(model=tag,step=n,bank=bank,style=style,
                        A=pct(a[...,s]),B=pct(b[...,s]),both=pct(both[...,s]),gate2=pct(gate[...,s]),
                        kept=pct(both[...,s][original]),spill=pct(spill[...,s]),
                        new_wins=pct(target[...,s]>=60),lost=pct((fixed & ~both)[...,s]),
                        both_min=pct(perseed.min()),both_max=pct(perseed.max())))
    # Cross-check all shared metrics, not just the headline.
    fields=('model','step','bank','style')
    lookup=lambda row:tuple(str(row[f]) for f in fields)
    with (ROOT/'long/old.csv').open() as file:
        ref={lookup(r):r for r in csv.DictReader(file) if r['read']=='warm' and r['arm']!='flow'}
    for row in rows:
        if row['model'] in old.TAGS:
            assert all(str(v)==ref[lookup(row)][k] for k,v in row.items())
    emit('old.csv',rows)
    emit('new.csv',novel)
    matched(d,truth)

if __name__=='__main__':
    with np.load(HERE/'evidence.npz',allow_pickle=False) as z: data=dict(z)
    verify(data)
    report(data)
