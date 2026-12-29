"""Read saved contrasts and build supervised controls without any network fitting."""
import csv,hashlib,json,os,sys
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from inclination35 import data
from deviation35 import held_inputs
import torch
SEEDS=(19,71,233,509,997)
STAGES='start cold flow32 reverse4 reverse8 reverse16 reverse32 reverse64'.split()
EPS=1.e-6


def checks():
    lock=json.loads((ROOT/'results/deviation-lock.json').read_text())
    for name,checksum in lock.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==checksum
    files=[ROOT/'transfer_cues/cues.json', ROOT/'implicit_cues/cues.json']
    assert hashlib.sha256(files[1].read_bytes()).hexdigest()==(files[1].parent/'material.sha256').read_text().split()[0]
    assert len({x[0] for f in files for x in json.loads(f.read_text())})==48
    rng=np.random.default_rng(35178)
    topics=rng.permutation(24).reshape(3,8)
    forms=rng.permutation(12).reshape(3,4)
    hidden=np.random.default_rng(35874).permutation(24).reshape(3,8)
    checks=[]
    for fold in range(3):
        explicit=set(range(24))-set(topics[fold])
        actions=set(range(12))-set(forms[fold])
        assert len(explicit)==16 and len(actions)==8
        for seed in SEEDS:
            x,y,probe,measure,reverse=data(fold,seed)
            held=held_inputs(fold,seed)
            assert np.array_equal(held[:16],probe)
            for ids,expected in ((probe,topics[fold]),(measure-48,forms[fold]),(held[16:]-72,hidden[fold])):
                assert np.array_equal(ids.reshape(-1,2),2*expected[:,None]+[0,1])
            assert set(x//2)==explicit and len(np.unique(x))==32
            assert set((y.ravel()-48)//2)==actions
            assert set(held).isdisjoint(x) and set(measure).isdisjoint(y.ravel())
            for col,j in enumerate(np.unique(x//2)):
                pair=y[:,np.argsort(x)[2*col:2*col+2]]
                assert np.unique(pair//2).size==1
                assert (pair[:,0]^1==pair[:,1]).all()
                assert np.array_equal(pair[:2]%2,[[0,1],[1,0]]) and np.array_equal(pair[2]^1,pair[3])
            assert sum(y[2]%2==x%2)==16
            assert all(len(np.unique(row))==16 and (np.unique(row,return_counts=True)[1]==2).all() for row in y)
            assert all(np.array_equal(np.sort(c),np.arange(32)) for c in np.split(reverse,2))
        checks.append(dict(explicit=topics[fold].tolist(),implicit=hidden[fold].tolist(),wordings=forms[fold].tolist()))
    return checks


def indicators(a):
    # Split the four required choices explicitly. + means trial, - means ask.
    u,v,w,x=[a[:,:,i,:,j].astype(float) for i,j in ((0,0),(0,1),(1,0),(1,1))]
    four=(u>EPS)&(v<-EPS)&(w<-EPS)&(x>EPS)
    inv=(u<-EPS)&(v>EPS)&(w>EPS)&(x<-EPS)
    diff=(u-v-w+x)/4
    return four,inv,diff


def metrics(a,ref):
    assert a.shape==(5,3,4,8,2) and np.isfinite(a).all()
    good,inv,eff=indicators(a)
    mixed,mi,meff=indicators(a[:,:,[2,3,0,1]])
    sign=np.sign(a[:,:,:2])* (np.abs(a[:,:,:2])>EPS)
    signed=sign*np.array([[1,-1],[-1,1]])[:,None,:]
    calc=dict(four=good.mean(),opposite=inv.mean(),shuffled_four=mixed.mean(),shuffled_opposite=mi.mean(),
              single=(signed>0).mean(),opposite_single=(signed<0).mean(),tied=(signed==0).mean(),
              interaction=(eff>EPS).mean(),reverse_interaction=(eff<-EPS).mean(),
              shuffled_interaction=(meff>EPS).mean(),effect=eff.mean(),shuffled_effect=meff.mean(),
              seeds=good.mean((1,2)),per_topic=good.mean(0))
    if ref is not None:
        assert set(calc)==set(ref)
        for k,v in calc.items():
            np.testing.assert_allclose(v,ref[k],rtol=0,atol=1.e-7 if 'effect' in k else 1.e-12)
    noflip=((sign[...,0]==sign[...,1])&(sign[...,0]!=0)).all(2)
    return dict(four=int(good.sum()),inverse=int(inv.sum()),interaction=int((eff>EPS).sum()),
        positive_without_any_choice_change=int((noflip&(eff>EPS)).sum()),
        both_tight=int((signed[...,0]>0).all(2).sum()),both_loose=int((signed[...,1]>0).all(2).sum()),
        both_people_slopes=int(((a[:,:,0,:,0]-a[:,:,0,:,1]>2*EPS)&(a[:,:,1,:,1]-a[:,:,1,:,0]>2*EPS)).sum()),
        shuffled_four=int(mixed.sum()),topics_at_least_3=int((good.sum(0)>=3).sum()),
        topics_all_5=int(good.all(0).sum()))


def trajectory(tensor,ref):
    first=indicators(tensor[:,:,0])[0]
    for i,stage in enumerate(STAGES):
        s=tensor[:,:,i]
        yield dict(stage=stage,**metrics(s,ref[stage]),
                   same_group_to_inverse=int((first&indicators(s)[1]).sum()))


def old():
    folder=ROOT/'results/inclination'
    refs=json.loads((folder/'scores.json').read_text())
    for f in sorted(folder.glob('*.npz')):
        with np.load(f) as raw:
            for k in ('margin','smooth'):
                for row in trajectory(raw[k],refs[f.stem][k]):
                    yield dict(tag=f.stem,signal=k,cues='explicit',**row)


def new():
    folder=ROOT/'results/displacement'
    refs=json.loads((folder/'scores.json').read_text())
    for tag in ('ctx','flat','paired','float_in','float_both'):
        with np.load(folder/(tag+'.npz')) as raw:
            tensor=raw['margins']
            for i,k in enumerate(('whole','displacement','continuous')):
                for c,kind in enumerate(('explicit','implicit')):
                    for row in trajectory(tensor[:,:,:,i,c],refs[tag][kind+'_'+k]):
                        yield dict(tag=tag,signal=k,cues=kind,**row)
    with np.load(folder/'references.npz') as f:
        with np.load(ROOT/'results/inclination/rls_linear.npz') as base:
            assert np.allclose(f['rls'][:,:,0],base['margin'][:,:,0],atol=1.e-6,rtol=0)
        old_refs=json.loads((ROOT/'results/inclination/scores.json').read_text())
        for j,model in enumerate(('nearest','centroid')): metrics(f['ext'][:,:,j,0],old_refs[model])
        for tag,v in [('nearest',f['ext'][:,:,0]),('centroid',f['ext'][:,:,1]),('rls_linear',f['rls'])]:
            for c,kind in enumerate(('explicit','implicit')):
                yield dict(tag=tag,signal='reference',cues=kind,stage='start',**metrics(v[:,:,c],refs[tag][kind]))


def unit(a):
    return a / np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-8)


def controls():
    # Same observed action labels as the two reference classifiers. Midpoint
    # computed only on 32 training inputs. No test theme or action vectors.
    items=[]
    for folder in ('transfer_cues','implicit_cues'):
        with np.load(ROOT/folder/'cache.npz') as f:
            items.append((f['raw'],f['text']))
    raw=unit(np.concatenate([a for a,b in items]).astype(float))
    txt=np.concatenate([b for a,b in items])
    assert len(txt)==len(set(txt))==120
    center=torch.load(ROOT.parent/'30/results/projection.pt',map_location='cpu',weights_only=True)['center']
    z=unit(np.concatenate([a for a,b in items]).astype(float)-center.numpy())
    vocab=sorted({c for s in txt for c in s if '\u4e00'<=c<='\u9fff'})
    chars=np.array([[s.count(c) for c in vocab] for s in txt],float)
    removed=chars.copy()
    removed[:,[vocab.index(c) for c in '了还刚才']]=0
    refs=json.loads((ROOT/'results/displacement/scores.json').read_text())
    for label,bank,subtract in [('centroid',raw,False),('midpoint_raw',raw,True),('midpoint_z',z,True),
                                ('midpoint_chars',unit(chars),True),('omit_four_chars',unit(removed),True)]:
        vals=[]
        for seed in SEEDS:
            for fold in range(3):
                train,y,*_=data(fold,seed)
                probe=held_inputs(fold,seed)
                x=bank[train]
                test=bank[probe]
                scores=[]
                for answers in y:
                    trial=x[answers%2==0].mean(0)
                    ask=x[answers%2==1].mean(0)
                    scores.append((test-(trial+ask)/2 if subtract else test)@(trial-ask))
                vals.append(np.array(scores).reshape(4,2,8,2))
        vals=np.stack(vals).reshape(5,3,4,2,8,2)
        for h,kind in enumerate(('explicit','implicit')):
            ref=refs[label][kind] if label=='centroid' else None
            yield dict(tag=label,signal='control',cues=kind,stage='start',**metrics(vals[:,:,:,h],ref))


def bias():
    for tag,k in [('ctx',1),('flat',1),('float_in',1),('float_both',1),('float_both',2)]:
        with np.load(ROOT/'results/displacement'/(tag+'.npz')) as f:
            a=f['margins'][:,:,0,k].astype(float)
        x,y=a[:,:,0],a[:,:,1]
        per_pair=y.mean(-1,keepdims=True)
        other_seven=(per_pair.sum(-2,keepdims=True)-per_pair)/7
        four=lambda v:int(indicators(v)[0].sum())
        stats=dict(explicit=[round(float(v),6) for v in x.mean((0,1,3,4))[:2]],
                   implicit=[round(float(v),6) for v in y.mean((0,1,3,4))[:2]],
                   unshifted=four(y),subtract_explicit=four(y-x.mean((-1,-2),keepdims=True)),
                   other_seven=four(y-other_seven),same_pair=four(y-per_pair))
        assert np.allclose(indicators(y-other_seven)[2],indicators(y)[2])
        yield tag+('_continuous' if k==2 else '_displacement'),stats


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    folds=checks()
    if '--bias' in sys.argv:
        print(json.dumps(dict(folds=folds,bias=dict(bias())),indent=2))
        raise SystemExit(0)
    rows=[*old(),*new(),*controls()]
    w=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
