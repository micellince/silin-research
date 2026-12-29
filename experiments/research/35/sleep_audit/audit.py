"""Read only the archived scores. Cross-check the common subjects and count paired changes."""
import os,json,sys,csv
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results'
MODES=['habit','facts_then_habit','habit_then_facts','interleaved','other_facts','same_vocabulary']
HEADS=['global','local','random','ignore_query','oracle']
TYPES=['explicit','implicit']


def hits(a):
    # seed, fold, habit direction, fact assignment, type, theme, pressure.
    assert a.shape==(5,3,2,2,2,8,2) and np.isfinite(a).all()
    items=np.stack([a[:,:,0,...,0]>1e-6,a[:,:,0,...,1]<-1e-6,
                    a[:,:,1,...,0]<-1e-6,a[:,:,1,...,1]>1e-6])
    return items,items.all(0)


def verify():
    with np.load(DATA/'joint/evidence.npz') as joint, np.load(DATA/'rank/evidence.npz') as rank, np.load(DATA/'sleep/evidence.npz') as sleep:
        x=sleep['margin']
        meta=sleep['meta']
        assert np.array_equal(x[:,:,:4,:,:,0],joint['effect'][:,:,1:])
        assert np.array_equal(x[:,:,:4,:,:,0],rank['margin'][:,:,:,:,:,0])
        assert np.array_equal(x[:,:,:4,:,:,4],rank['margin'][:,:,:,:,:,2])
        assert np.allclose(meta[:,:,:4,...,1],rank['audit'][...,4],atol=1e-9,rtol=0)
        for i in (0,5):
            assert np.array_equal(x[:,:,i,:,0],x[:,:,i,:,1])
            assert not meta[:,:,i,...,0].any()
            assert np.array_equal(x[:,:,i,:,:,0],x[:,:,i,:,:,1])
        original=joint['address'][:,:,4]
    report=json.loads((DATA/'sleep/scores.json').read_text())
    for i,mode in enumerate(MODES):
        assert report[mode]['active']==int(meta[:,:,i,...,0].sum())
        for j,head in enumerate(HEADS):
            items,all_ok=hits(x[:,:,i,:,:,j])
            for k,kind in enumerate(TYPES):
                h=all_ok[:,:,:,k]
                expected=report[mode][head][kind]
                assert expected['correct_groups']==int(h.sum()) and expected['four']==h.sum()/240
                assert expected['both_facts']==h.all(2).sum()/120
                assert expected['single']==items[:,:,:,:,k].sum()/960
                assert np.array_equal(h.sum((1,2,3))/48,expected['per_seed'])
    return [hits(y)[1] for y in (x[:,:,3,:,:,0],x[:,:,3,:,:,1],original)]


def paired(a,b):
    return dict(before=int(a.sum()),after=int(b.sum()),retained=int((a&b).sum()),
                gained=int((~a&b).sum()),lost=int((a&~b).sum()),neither=int((~a&~b).sum()))


def inspect():
    before,after,b=verify()
    result={}
    rows=[]
    for i,kind in enumerate(TYPES):
        src=('transfer_cues','implicit_cues')[i]
        order=np.random.default_rng((35178,35874)[i]).permutation(24)
        names=np.array(json.loads((ROOT/src/'cues.json').read_text()))[order,0]
        u,v,w=[a[:,:,:,i] for a in (before,after,b)]
        result[kind]=dict(global_vs_local=paired(u,v),original_B_vs_local=paired(w,v),
                both_assignments=paired(u.all(2),v.all(2)),
                improved=int((v.sum((0,2))>u.sum((0,2))).sum()),
                worsened=int((v.sum((0,2))<u.sum((0,2))).sum()),
                robust_topics=int((v.all(2).sum(0)>=3).sum()))
        for idx,name in enumerate(names):
            fold,q=divmod(idx,8)
            rows.append(dict(kind=kind,theme=name,fold=fold,
                **paired(u[:,fold,:,q],v[:,fold,:,q]),
                both_facts_seeds=int(v[:,fold,:,q].all(1).sum()),B=int(w[:,fold,:,q].sum())))
    return result,rows


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    result,rows=inspect()
    if '--topics' in sys.argv:
        printer=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
        printer.writeheader()
        printer.writerows(rows)
    else: print(json.dumps(result,indent=2))
