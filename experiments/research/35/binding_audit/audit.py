"""Audit already-evaluated utterances only. No model trained or replayed here."""
import csv, hashlib, json, os, re, sys
from pathlib import Path
from itertools import combinations
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
S=ROOT/'polarity'
D=ROOT/'results/binding'
SEEDS=[19,71,233,509,997]
MODES=['original','first','matched','other','contrast']
EPS=1.e-6


def views(sentence):
    # All features come from this single string. A lexical control is scored later.
    pieces=[p for p in re.split('[，。！？；]',sentence) if p]
    def shared(a,b): return len(os.path.commonprefix([a,b]))
    scores=sorted([(shared(a[::-1],b[::-1]),a,b) for a,b in combinations(pieces,2)],reverse=True)
    best,a,b=scores[0]
    assert best>=2 and best>scores[1][0]
    others=[s for s in pieces if s not in (a,b)]
    match=lambda x:max(shared(x,p) for p in others)
    assert match(a)!=match(b) and max(match(a),match(b))>=2
    m,o=sorted((a,b),key=match,reverse=True)
    remove=lambda x:'，'.join(s for s in pieces if s!=x)+'？'
    # A separate two-character shortcut needs neither the suffix rule nor an encoder.
    marked=[x for x in pieces if '才' in x or '就' in x]
    unmarked=[x for x in pieces if x not in marked]
    assert len(marked)==2 and sentence.count('才')==sentence.count('就')==1
    chosen=[x for x in marked if any(x[:2]==p[:2] for p in unmarked)]
    assert chosen==[m]
    return [sentence,remove(b),remove(o),remove(m)],int('才' in m),int(m==b)


def ternary(bits):
    neg,pos=bits
    assert not np.bitwise_and(neg,pos).any()
    return np.unpackbits(pos,axis=-1).astype('i1')-np.unpackbits(neg,axis=-1).astype('i1')


def unit(a):
    x=a.astype(float)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-8)


def features(x,codes):
    import torch as t
    t.set_num_threads(1)
    mu=t.load(ROOT.parent/'30/results/projection.pt',map_location='cpu',weights_only=True)['center']
    a=t.from_numpy(x)
    norm=lambda z:t.nn.functional.normalize(z,dim=-1)
    z=t.cat([norm(a-mu),norm(a[2]-a[3])[None]])
    for s,seed in enumerate(SEEDS):
        w=t.randn(4096,512,generator=t.Generator().manual_seed(33000+seed))[:1024]
        for v,row in enumerate(z):
            y=norm(row)@w.T
            assert np.array_equal(codes[s,v],(y>.42).int().numpy()-(y<-.42).int().numpy())
    return z.numpy().astype(float)


def evaluate(a,group):
    # a axes are seed, fold, habit, facts, theme, timing.
    x,y,u,v=(a[:,:,j,:,:,k] for j,k in np.ndindex(2,2))
    tight=(x>EPS)&(u<-EPS)
    loose=(y<-EPS)&(v>EPS)
    ok=tight&loose
    inv=(x<-EPS)&(y>EPS)&(u>EPS)&(v<-EPS)
    effect=(x-y-u+v)/4
    crossed=(tight[...,None]&loose[...,None,:])[...,~np.eye(16,dtype=bool)]
    assert ok.size==480 and crossed.size==7200
    return dict(four=int(ok.sum()),reversed=int(inv.sum()),relative=int((effect>EPS).sum()),
        ties=int((abs(effect)<=EPS).sum()),mean_delta=float(effect.mean()),
        per_topic_delta=effect.mean((0,1,2)).tolist(),topics=ok.sum((0,1,2)).tolist(),
        seeds=ok.sum((1,2,3)).tolist(),topics_by_seed=ok.sum((1,2)).tolist(),
        both_facts=int(ok.all(2).sum()),all_folds_and_facts=int(ok.all((1,2)).sum()),
        tight=int(tight.sum()),loose=int(loose.sum()),mismatched_topics=int(crossed.sum()),
        first_mixed=int(ok[...,group==0].sum()),first_matches=int(ok[...,group==1].sum()),
        first_other=int(ok[...,group==2].sum()))

def swap_source(m,o):
    # Keep each receiver and donor in the same seed, fold, habit and fact world.
    # This diagnostic alone uses pressure labels to align distinct topics.
    def count(r):
        z=m[...,None,:]-r[...,None,:,:]
        sign=np.array([[1,-1],[-1,1]])[None,None,:,None,None,None,:]
        ok=(z*sign>EPS).all(axis=(2,-1))
        return [int(np.trace(ok,axis1=-2,axis2=-1).sum()),
                int(ok[...,~np.eye(16,dtype=bool)].sum())]
    return dict(aligned=count(o),swapped=count(o[...,::-1]))


def audit():
    with np.load(S/'cache.npz') as f, np.load(ROOT/'clause35.npz') as v:
        stored,raw=v['text'],v['raw']
        assert np.array_equal(stored[0],f['text']) and v['active'].all() and np.array_equal(raw[0],f['raw'])
        assert f['checks']==v['checks']
    generated,lexical,slot=zip(*(views(s) for s in stored[0]))
    assert np.array_equal(np.array(generated).T,stored)
    assert len(set(stored[0]))==32
    assert list(stored[0])==sorted(stored[0],key=lambda s:hashlib.sha256(s.encode()).hexdigest())
    with np.load(D/'evidence.npz') as z:
        coded,signal,anchors=[ternary(z[k]) for k in ('input','signal','targets')]
    projected=features(raw,coded)
    assert coded.shape==(5,5,32,1024) and signal.shape==(5,3,2,2,5,32,2,256)
    assert anchors.shape==(5,3,8,256)
    for n,s in enumerate(slot):
        assert np.array_equal(raw[1,n],raw[2+s,n])
        assert np.array_equal(signal[:,:,:,:,1,n],signal[:,:,:,:,2+s,n])
    with np.load(S/'signals.npz') as src:
        assert np.array_equal(src['seeds'],SEEDS) and src['active'].all()
        assert list(src['hashes'])==[hashlib.sha256(t.encode()).hexdigest() for t in stored[0]]
        for j,key in enumerate(('B','C')):
            assert np.array_equal(ternary(src[key]),signal[:,:,:,:,0,:,j])
    y=unit(anchors)
    axis=(y[:,:,::2]-y[:,:,1::2]).mean(2)
    values=np.einsum('sfhwvnpd,sfd->sfhwvnp',unit(signal),axis)
    # First point at which the testing order, pressure labels and twins are loaded.
    order=json.loads((S/'questions.json').read_text())
    pair=np.array([[list(stored[0]).index(s) for s in p] for p in order])
    assert np.array_equal(np.sort(pair.ravel()),np.arange(32))
    marks=np.asarray(lexical)[pair]
    slots=np.asarray(slot)[pair]
    group=np.where(slots[:,0]!=slots[:,1],0,1+slots[:,0])
    assert np.bincount(group).tolist()==[8,4,4]
    sim=(projected[4,pair[:,0]]*projected[4,pair[:,1]]).sum(-1)
    assert np.all(marks==np.arange(2))
    assert np.array_equal(stored[1],np.where(slot,stored[3],stored[2]))
    orientation=1-2*slots
    assert (orientation==1).sum()==16
    twins=unit(raw[2,pair]-raw[2,pair[:,::-1]])
    assert np.allclose(twins[:,0],-twins[:,1])
    to_twin=(twins*projected[4,pair]).sum(-1)
    report=dict(lexical=int((marks==np.arange(2)).sum()),different_slot=np.bincount(group).tolist(),
                group=group.tolist(),twin_subtraction_cosine=to_twin.tolist(),
                same_twin_view=int((stored[2,pair]==stored[3,pair[:,::-1]]).sum()),
                same_twin_code=int((raw[2,pair]==raw[3,pair[:,::-1]]).all(-1).sum()),
                contrast_cosine=sim.tolist())
    change=lambda x:float((x[...,pair[:,0],:]!=x[...,pair[:,1],:]).mean())
    official=json.loads((D/'scores.json').read_text())
    assert official['routed']==len(generated)==32
    for i,mode in enumerate(MODES):
        row=report[mode]={}
        row['cosine']=float((projected[i,pair[:,0]]*projected[i,pair[:,1]]).sum(-1).mean())
        # Equal and opposite pressure on distinct topics, no fitted direction.
        a,b=projected[i,pair[:,0]],projected[i,pair[:,1]]
        mask=~np.eye(16,dtype=bool)
        row['same_pressure']=float((a@a.T+b@b.T)[mask].mean()/2)
        row['opposite_pressure']=float((a@b.T)[mask].mean())
        row['input_changes']=change(coded[:,i])
        for j,name in enumerate(('B','C')):
            v=values[:,:,:,:,i,:,j][...,pair]
            row[name]=evaluate(v,group)
            row[name]['changes']=change(signal[:,:,:,:,i,:,j])
            if i==0:
                with np.load(S/'margins.npz') as src: assert np.allclose(v,src[name],rtol=0,atol=1.e-6)
            for key,ref in official[mode][name].items():
                np.testing.assert_allclose(row[name][key],ref,rtol=0,atol=1e-6)
        for key in ('cosine','input_changes'): assert abs(row[key]-official[mode][key])<1.e-6
    for j,name in enumerate(('B','C')):
        m,o=[values[:,:,:,:,i,:,j][...,pair] for i in (2,3)]
        report.setdefault('subtract_margins',{})[name]=evaluate(m-o,group)
        report['subtract_margins'][name]['donor_check']=swap_source(m,o)
        assert report['subtract_margins'][name]['donor_check']['aligned'][0]==report['subtract_margins'][name]['four']
        report.setdefault('flip_other',{})[name]=evaluate(-o,group)
        report.setdefault('first_minus_last_margins',{})[name]=evaluate((m-o)*orientation,group)
    # For the frozen linear_ctx profile only, the B path is odd in its input.
    # Thus an order-only subtraction can be derived analytically for B but not C.
    report['first_minus_last_derived']={'B':evaluate(values[:,:,:,:,4,:,0][...,pair]*orientation,group)}
    return report


def table(r):
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['mode','port','pair','first_view','contrast_cosine',
                *['seed_'+str(s)+'_of6' for s in SEEDS],'four_of30','mean_delta'])
    for mode in MODES+['subtract_margins','flip_other','first_minus_last_margins','first_minus_last_derived']:
        for port in ['B','C']:
            if port not in r[mode]: continue
            sub=r[mode][port]
            for i,g in enumerate(r['group']):
                w.writerow([mode,port,i+1,['mixed','matched','other'][g],r['contrast_cosine'][i],
                            *[a[i] for a in sub['topics_by_seed']],sub['topics'][i],sub['per_topic_delta'][i]])


if __name__=='__main__':
    if sys.argv[1:] not in ([],['--topics']):
        raise SystemExit('usage: audit.py [--topics]')
    results=audit()
    if sys.argv[1:]: table(results)
    else: print(json.dumps(results,indent=2,allow_nan=False))
