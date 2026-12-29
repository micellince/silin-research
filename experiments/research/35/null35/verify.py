"""Independent offline verifier. Requires NumPy and this directory's evidence.npz."""
import hashlib,json,os,sys
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
SEEDS=(19,71,233,509,997)
EPS=1e-6


def decode(a):
    n,p=a
    assert not np.bitwise_and(n,p).any()
    return np.unpackbits(p,axis=-1).astype('i1')-np.unpackbits(n,axis=-1).astype('i1')


def unit(x):
    z=x.astype('f8')
    d=np.linalg.norm(z,axis=-1,keepdims=True)
    return z/np.maximum(d,1e-8)


def histories(z,trits):
    data=z['histories']
    probe=z['questions']
    held=z['held']
    assert data.shape==(5,3,9,2,2,92,2) and np.array_equal(z['seeds'],SEEDS)
    assert probe.shape==(5,3,32) and held.shape==(5,3,8)
    assert np.all(probe==probe[:1]) and np.all(held==held[:1])
    assert np.array_equal(np.sort(probe[0].ravel()),np.r_[280:328,352:400])
    assert np.array_equal(np.sort(held[0].ravel()),np.arange(328,352))
    assert np.array_equal(probe[...,::2]^1,probe[...,1::2]) and np.all(probe[...,::2]%2==0)
    assert np.array_equal(held[...,::2]^1,held[...,1::2]) and np.all(held[...,::2]%2==0)
    unique=distinct=0
    weights=np.zeros((5,3,8))
    for i,k in np.ndindex(5,3):
        s=data[i,k]
        q=s[0,0,0,:,0]
        assert np.all(s[...,0]==q)
        facts=np.flatnonzero(q<280)
        acts=np.flatnonzero(q>=280)
        assert np.array_equal(np.sort(q[facts]),np.arange(60))
        assert len(set(q[acts]))==len(acts)==32 and np.all(q[acts]<328)
        assert np.all(probe[i,k,:16]<328) and np.all(probe[i,k,16:]>=352)
        assert not set(s.ravel())&set(np.r_[probe[i,k],held[i,k]])
        y=s[...,1]
        assert np.all(y[...,facts]==y[0,0][:,facts])
        assert np.all(np.sort(y[...,facts],axis=-1)==np.arange(220,280))
        assert int((y[0,0,0,facts]!=y[0,0,1,facts]).sum())==40
        a=y[...,acts]
        assert np.all(a==a[:,:,:1,:])
        assert np.all(a[:,1]==(a[:,0]^1)) and np.all((a[0,0,0]%2)==q[acts]%2)
        assert np.all((a>=328)&(a<352))
        assert np.all(np.sort(a,axis=-1)==np.sort(a[0,0,0]))
        # Reconstruct original temporal pairs by ID, not by their timing in the story.
        loc={int(q[r]):r for r in acts}
        pairs=np.asarray([[loc[t],loc[t+1]] for t in sorted(loc) if t%2==0])
        assert pairs.shape==(16,2)
        orig=y[0,0,0,pairs]
        assert np.array_equal(orig[:,0]^1,orig[:,1])
        assert np.array_equal(y[0,::-1][...,pairs],y[0][...,pairs][...,::-1])
        assert np.all(y[0,::-1][...,facts]==y[0][...,facts])
        # Exactly one swapped topic per wording. Same mask for both habits and fact worlds.
        flip=y[1:,...,pairs]!=y[:1,...,pairs]
        mask=flip[:,0,0,:,0]
        assert np.all(flip==mask[:,None,None,:,None]) and np.all(mask.sum(1)==8)
        assert np.all(y[1:,...,pairs]==np.where(flip,y[:1,...,pairs][...,::-1],y[:1,...,pairs]))
        form=np.unique(orig[:,0])
        assert len(form)==8
        for j,chosen in enumerate(mask):
            coins=np.random.default_rng([353591,SEEDS[i],k,j]).integers(0,2,8)
            for r,b in zip(form,coins):
                assert chosen[orig[:,0]==r].tolist()==[b==0,b==1]
        assert np.all(np.sort(y[1:,...,pairs],axis=-2)==np.sort(np.unique(orig))[:,None])
        distinct+=len({row.tobytes() for row in mask})
        unique+=len({row.tobytes() for row in s[1:].reshape(-1,92,2)})
        # A complement is the same two histories with subject order reversed.
        pairs_seen={}
        for j,m in enumerate(mask):
            key=(m^m[0]).tobytes()
            if key in pairs_seen:
                ref=pairs_seen[key]
                expected=trits[i,k,ref+1]
                if mask[ref,0]!=m[0]:expected=expected[::-1]
                assert np.array_equal(expected,trits[i,k,j+1])
            else:
                pairs_seen[key]=j
        weights[i,k,list(pairs_seen.values())]=1/len(pairs_seen)
    assert unique==int(z['unique_new'])==int(np.count_nonzero(weights))*4
    return weights,dict(draws=120,distinct_within_blocks=distinct,distinct_up_to_complement=unique//4,
                unique_new_histories=unique,full_reversal_matches_original_swapped=True,
                wording_balanced=True)


def describe(x,weights=None):
    # shape [seed,fold,draw,habit,fact,topic,condition]
    signed=x*np.array([[1,-1],[-1,1]])[None,None,None,:,None,None,:]
    ok=(signed>EPS).all((3,6))
    rev=(signed< -EPS).all((3,6))
    d=signed.mean((3,6))
    pos=d>EPS
    tie=np.abs(d)<=EPS
    assert ok.size==5*3*x.shape[2]*x.shape[4]*8
    def detail(v):
        return dict(count=int(v.sum()),rate=float(v.mean()),
                    per_seed=v.sum((1,2,3,4)).tolist(),
                    per_draw=v.sum((0,1,3,4)).tolist(),
                    per_topic=v.sum((0,2,3)).tolist())
    report=dict(n=int(ok.size),four=detail(ok),positive=detail(pos),four_reversed=int(rev.sum()),
                interaction_ties=int(tie.sum()),interaction_mean=float(d.mean()),single_ties=int((abs(x)<=EPS).sum()))
    if weights is not None:
        # Equal average over seed-folds, each distinct unordered history pair
        # within the block given the same weight and both label orders.
        averaged=(ok.astype(float)+rev)*.5
        report['unique_symmetrized_four_rate']=float((averaged*weights[...,None,None]).sum(2).mean())
    return report


def compare_original(data,signals):
    with np.load(HERE.parent/'results/joint/evidence.npz') as j:
        b=decode(j['B'][:,:,4,:,:,:,40:72].transpose(4,0,1,2,3,5,6))
        assert np.array_equal(b,signals[:,:,0,:,:,0])
        assert np.array_equal(data[:,:,:,:,0],j['address'][:,:,4])
    with np.load(HERE.parent/'results/sleep/evidence.npz') as s:
        assert np.array_equal(data[:,:,:,:,1],s['margin'][:,:,3,:,:,1])


def paired(original,masked):
    def compare(dimension):
        lhs=np.asarray(original['four'][dimension])*8
        rhs=np.asarray(masked['four'][dimension])
        return dict(higher=int((lhs>rhs).sum()),equal=int((lhs==rhs).sum()),lower=int((lhs<rhs).sum()))
    return dict(topics=compare('per_topic'),seeds=compare('per_seed'))


def verify(source=False):
    with np.load(HERE/'evidence.npz',allow_pickle=False) as z:
        if source:
            for fn,h in json.loads(z['source'].item()).items():
                assert hashlib.sha256((HERE.parent/fn).read_bytes()).hexdigest()==h,fn
        trits=decode(z['trits'])
        weights,checks=histories(z,trits)
        refs=decode(z['refs'])
        assert trits.shape==(5,3,9,2,2,2,32,256) and refs.shape==(5,3,8,256)
        on=z['active']
        assert on.shape==trits.shape[:5]
        checks.update(fallback_original=int((~on[:,:,0]).sum()),fallback_masked=int((~on[:,:,1:]).sum()))
        # Compute cosine difference against the four archived held reply pairs.
        r=unit(refs)
        axis=(r[:,:,::2]-r[:,:,1::2]).mean(2)
        scores=np.einsum('skdhfpqv,skv->skdhfpq',unit(trits),axis).reshape(5,3,9,2,2,2,2,8,2)
        old=z['original_scores']
        if source: compare_original(old,trits)
        current=scores[:,:,0]
        assert np.allclose(current,old,rtol=0,atol=EPS)
        def direction(v):return (v>EPS).astype(int)-(v< -EPS).astype(int)
        def interaction(v):return ((v[:,:,0,...,0]-v[:,:,0,...,1])-(v[:,:,1,...,0]-v[:,:,1,...,1]))*.25
        assert np.array_equal(direction(old),direction(current))
        assert np.array_equal(direction(interaction(old)),direction(interaction(current)))
        checks['original_max_error']=float(np.max(abs(current-old)))
        questions=z['questions'][0,:,::2].reshape(3,2,8)
    report=dict(checks=checks,seeds=list(SEEDS),topic_order=dict(
        explicit=((questions[:,0]-280)//2).tolist(),implicit=((questions[:,1]-352)//2).tolist()))
    for group,facts in [('fact0',slice(0,1)),('fact1',slice(1,2)),('both',slice(None))]:
        out=report[group]={}
        for p,port in enumerate(('B','C')):
            out[port]={}
            for a,kind in enumerate(('explicit','implicit')):
                x=scores[:,:,:,:,facts,p,a]
                o=describe(x[:,:,:1])
                m=describe(x[:,:,1:],weights)
                b=describe(x[:,:,:1,::-1])
                assert o['four_reversed']==b['four']['count']
                assert o['positive']['count']+b['positive']['count']+o['interaction_ties']==o['n']
                out[port][kind]=dict(original=o,masked=m,all_swapped=b,original_vs_masked_four=paired(o,m))
    return report


def compare_json(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare_json(a[k],b[k])
    elif isinstance(a,float):
        assert abs(a-b)<1e-12
    else:
        assert a==b


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    result=verify('--source' in sys.argv)
    if '--check' in sys.argv:
        compare_json(result,json.loads((HERE/'result.json').read_text()))
        print('Verified histories, frozen scores, all rows and result.json')
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
