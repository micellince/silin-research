"""Independent scorer of the mixed task. No imports from the experiment."""
import os, json
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/mixed'
SEEDS=(19,71,233,509,997)
TAGS='delta_pair delta_dual delta_half delta_all rls_pair rls_dual rls_linear rls_half rls_all fine_dual fine_half fixed_zero'.split()
MODES=['reset','continuous','interrupted']
CASES='base cue_near cue_casual q_near q_casual after cold end'.split()
Q=np.array([q for q in range(60) if q%6 in (1,2,3,4)])


def design(seed):
    rng=np.random.default_rng(seed+35775)
    bits=rng.integers(0,2,10)
    polarity=rng.permutation([0,1]*10)
    first=rng.permutation([0,1]*20)
    seq=[rng.permutation(40) for h in range(2)]
    archive=rng.permutation(60)
    cond=np.empty((2,20),bool)
    answers=np.empty((2,2,2,40),int)
    rows=np.empty((2,2,80,3),int)
    for p,w in np.ndindex(2,2):
        for j in range(20):
            cond[p,j]=(j%2)^int(bits[j//2])^p
        for h,block in enumerate(seq):
            for n,i in enumerate(block):
                c=int(first[i])^h
                swapped=bool(polarity[i//2])^bool(w)^(bool(c) and cond[p,i//2])
                ans=Q[int(i)^int(swapped)]
                rows[p,w,40*h+n]=[Q[i],c,ans]
                answers[p,w,c,i]=ans
        assert (np.sort(rows[p,w,:,2])==np.repeat(Q,2)).all()
        assert np.unique(rows[p,w,:,:2],axis=0).shape==(80,2)
    assert (cond.reshape(2,10,2).sum(-1)==1).all() and (cond.sum(0)==1).all()
    assert (answers[:,0]!=answers[:,1]).all()
    return rows.reshape(4,80,3),cond,answers,archive


def score(ix,accept,change,truth,cond):
    # Group by pair and by topic *before* requiring all four or all eight hits.
    hit=(ix==truth).reshape(5,2,2,2,10,2,2)
    ok=hit.transpose(0,1,4,5,6,2,3).reshape(5,2,10,2,2,4)
    passed=(accept & (ix==truth)).transpose(0,1,4,2,3).reshape(ok.shape)
    diff=(ix[:,:,:,0]!=ix[:,:,:,1]) & (ix>=0).all(3)
    out={}
    for label,mask in [('stable',~cond),('switch',cond)]:
        groups=mask.reshape(5,2,10,2)
        h=ok[groups]
        indices=mask.repeat(2,axis=2)
        d=change.transpose(0,1,3,2,4)[indices]
        switches=diff.transpose(0,1,3,2)[indices]
        assert h.shape==(100,2,4) and d.shape==(200,2,2)
        out[label]=dict(single=int(h.sum())/800,four=int(h.all(-1).sum())/200,
            eight=int(h.all((1,2)).sum())/100,gated=int(passed[groups].all(-1).sum())/200,
            flip=int(switches.sum())/400,A=int(d[...,0].sum())/(400*1024),
            B=int(d[...,1].sum())/(400*256))
    out['balanced']=int(ok.all(-1).sum())/400
    out['floor']=min(out['stable']['four'],out['switch']['four'])
    out['both_pairs']=int(ok.all((3,4,5)).sum())/100
    return out


def references(fixture,truth,cond):
    # Exact-key table and the most recent answer for a repeated current question.
    controls={}
    for strategy in ('episodic','last'):
        ix=np.empty_like(truth)
        for s,(rows,*_) in enumerate(fixture):
            for flat,h in enumerate(rows):
                def key(q,c): return (q,c) if strategy=='episodic' else q
                memory={key(q,c):a for q,c,a in h}
                for c in (0,1):
                    ix[s,flat//2,flat%2,c]=[memory[key(q,c)] for q in Q]
        four=(ix==truth).all((2,3))
        controls[strategy]={label:float(four[mask.repeat(2,axis=2)].mean())
                            for label,mask in [('stable',~cond),('switch',cond)]}
    return controls


def tail(ix,truth,cond,last):
    # Leave out the complete theme of the last learned item, not just that question.
    away=Q[None,None,:]//6!=last[:,None,None]//6
    base,end=[(ix[1,:,j]==truth).all((2,3)) for j in (0,7)]
    out={}
    for label,mask in [('stable',~cond),('switch',cond)]:
        keep=mask.repeat(2,axis=2)&away
        assert keep.sum()==180
        a,b=base[keep],end[keep]
        out[label]=dict(base=int(a.sum()),end=int(b.sum()),
                        lost=int((a&~b).sum()),gained=int((b&~a).sum()))
    return out


def audit():
    fixture=[design(s) for s in SEEDS]
    truth=np.stack([r[2] for r in fixture])
    cond=np.stack([r[1] for r in fixture])
    raw=json.loads((DATA/'measures.json').read_text())
    assert set(raw)==set(TAGS)=={p.stem for p in DATA.glob('*.npz')}
    total=0
    worst=0.
    results={}
    sensitivity={}
    last=np.array([x[0][0,-1,0] for x in fixture])
    for tag in TAGS:
        results[tag]={}
        with np.load(DATA/(tag+'.npz')) as z:
            assert set(z.files)=={'ix','accept','top','change'}
            ix,accepted,top,changes=(z[k] for k in ('ix','accept','top','change'))
        assert ix.shape==accepted.shape==top.shape==(3,5,8,2,2,2,40)
        assert changes.shape==(3,5,8,2,2,40,2) and changes.dtype==np.uint16
        assert accepted.dtype==np.bool_ and -1<=ix.min() and ix.max()<60
        assert np.isfinite(top).all() and np.max(np.abs(top))<=1.0001
        assert (changes<=[1024,256]).all() and (top[accepted]>=.32).all() and (ix[accepted]>=0).all()
        assert not changes[:,:,6].any()
        assert np.array_equal(ix[:,:,6,:,:,0],ix[:,:,6,:,:,1])
        if tag.endswith('_pair'): assert not changes[...,1].any()
        if tag=='fixed_zero': assert (ix==-1).all() and not top.any() and not changes[...,1].any()
        assert len(raw[tag])==24
        sensitivity[tag]=tail(ix,truth,cond,last)
        for m,name in enumerate(MODES):
            for c,case in enumerate(CASES):
                key=name+'_'+case
                rec=score(ix[m,:,c],accepted[m,:,c],changes[m,:,c],truth,cond)
                other=raw[tag][key]
                assert set(rec)==set(other)
                for name1,v in rec.items():
                    if isinstance(v,dict):
                        assert set(v)==set(other[name1])
                        diffs=[abs(x-other[name1][k]) for k,x in v.items()]
                    else: diffs=[abs(v-other[name1])]
                    worst=max(worst,max(diffs))
                    assert max(diffs)<1e-14,(tag,key,name1)
                    total+=len(diffs)
                if key in ('reset_base','continuous_base','continuous_end','interrupted_after'):
                    results[tag][key]=[rec[q]['four'] for q in ('stable','switch')]+[rec['both_pairs']]
    controls=references(fixture,truth,cond)
    assert json.loads((DATA/'positive.json').read_text())==controls
    return dict(files=len(TAGS),cells=total,max_abs_difference=worst,conditions=len(TAGS)*24,
                columns=['stable_four','switch_four','both_pairs'],summary=results,
                references=controls,excluding_last_topic=dict(denominator=180,results=sensitivity))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    print(json.dumps(audit(),indent=2))
