"""Scoring with numerical fixed-world replay. No model or outcome is fitted here."""
from corpus35 import (np, t, json, ROOT, OUT, IX, TARGET, histories, index_map, unpack,
                      Bank, SEEDS, NAMES, digest, save, Path)
import argparse
from network35 import normalize

WORLDS=index_map()       # [order, changed pair, version]
TRUTH=np.stack([histories(s)[1] for s in SEEDS])
LOOKUP=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1,dtype=np.uint8)


def distances(z):
    """Count exactly how many signed coordinates change under each intervention.

    The OR makes a sign reversal count once, rather than twice. Work in bytes
    here so the large 64x64 reference never has to expand its 275M symbols.
    """
    assert z.shape[:4]==(2,5,61,220)
    a=np.zeros((5,2,20,220),np.uint16)
    for u in (0,1):
        for i,(l,r) in enumerate(WORLDS[u]):
            neg,pos=z[:,:,l]^z[:,:,r]
            a[:,u,i]=LOOKUP[neg|pos].sum(-1)
    return a


def cosine(x,y):
    return (normalize(t.from_numpy(x).float())@normalize(t.from_numpy(y).float()).mT).numpy()


def decide(scores):
    assert scores.shape==(5,61,220,60) and np.isfinite(scores).all()
    peaks=np.partition(scores,-2,axis=-1)[...,-2:]
    top=peaks[...,1]
    gap=top-peaks[...,0]
    ix=np.where(gap>1e-6,scores.argmax(-1),-1).astype(np.int16)
    return ix,top,gap


def nearest(code):
    # A separate engineering baseline that stores questions next to replies.
    # Unlike the predictor it gets an actual question index. No test labels.
    sim=cosine(code[:220],code[:60])
    return np.stack([sim[:,g.argsort(axis=-1)].transpose(1,0,2) for g in TRUTH])


def to_evidence(p):
    row={}
    with np.load(p) as z:
        cfg=json.loads(z['spec'].item()) if 'spec' in z else {'width':int(z['width'])}
        if 'seeds' in z:
            assert list(z['seeds'])==list(SEEDS)
        for name in ['A','B','Q','warm_A']:
            if name not in z: continue
            bits=z[name]
            d=cfg['width'] if name.endswith('A') else cfg['relay']
            assert bits.shape[-1]==(d+7)//8
            assert not np.bitwise_and(*bits).any()
            row[name]=distances(bits)
            row[name+'_width']=d
            row[name+'_active']=LOOKUP[bits[:, :,0]].sum(axis=(0,-1)).astype(np.int16)
            # Does a different question affect this world at all?
            tmp=bits[:,:,0,120:180]
            flips=tmp^np.roll(tmp,6,axis=2)
            row[name+'_ask']=LOOKUP[flips[0]|flips[1]].sum(axis=-1).astype(np.int16)
        for k,prefix in [('scores',''),('warm_scores','warm_')]:
            if k not in z: continue
            scores=z[k]
            ix,top,gap=decide(scores)
            row[prefix+'ix']=ix
            row[prefix+'top']=top
            row[prefix+'gap']=gap
        if 'key' in z:
            keys=z['key']
            for name in ('B','Q'):
                responses=unpack(z[name],cfg['relay'])
                scores=np.stack([cosine(a,y) for a,y in zip(responses,keys)])
                if name=='B':
                    row['direct_ix'],row['direct_top'],row['direct_gap']=decide(scores)
                else:
                    assert np.allclose(scores,z['scores'],rtol=0,atol=2e-6)
        if 'surprise' in z:
            row['surprise']=z['surprise']
    return row


def save_ev(folder,tag,arrays):
    p=folder/(tag+'.npz')
    if p.exists():
        with np.load(p) as z:
            assert set(z.files)==set(arrays)
            for k in arrays:
                assert np.array_equal(z[k],arrays[k]),(p,k)
    else:
        with p.open('xb') as f: np.savez_compressed(f,**arrays)


def compare_change(raw,width,offset):
    # a: seed x order x intervention x 40 queries
    a=raw[...,offset+TARGET].astype(np.int32)
    mx=a.max(2,keepdims=True)
    wins=(a==mx)/(a==mx).sum(2,keepdims=True)
    ids=np.arange(20).repeat(2)
    w=wins[:,:,ids,np.arange(40)]
    selfv=a[:,:,ids,np.arange(40)]
    near=a[:,:,ids^1,np.arange(40)]
    far=(a.sum(2)-selfv-near)/18
    percase=w.reshape(5,2,20,2).mean((0,3))
    return dict(local=float(w[:,0].mean()),reverse=float(w[:,1].mean()),
                seeds=w.mean(-1).T.tolist(),percase=percase.tolist(),
                target=float(selfv[:,0].mean()/width),near=float(near[:,0].mean()/width),
                far=float(far[:,0].mean()/width),
                advantage=float((selfv[:,0]-near[:,0]).mean()/width),
                all_tied=float((a[:,0].max(1)==a[:,0].min(1)).mean()),
                unchanged=float((selfv[:,0]==0).mean()))


def score_choices(ix,top,gap,offset):
    pred=ix[...,offset+TARGET]
    conf=((top>=.32)&(gap>=.08)&(ix>=0))[...,offset+TARGET]
    actual=TRUTH[...,TARGET]
    assert pred.shape==actual.shape==(5,61,40)
    acc=pred==actual
    ids=np.arange(20).repeat(2)
    focus=np.arange(40)
    variants=[]
    for u in (0,1):
        x,y=WORLDS[u].T
        ok=acc[:,x[ids],focus]&acc[:,y[ids],focus]
        commit=conf[:,x[ids],focus]&conf[:,y[ids],focus]
        changed=pred[:,x]!=pred[:,y]
        mate=ok.reshape(5,20,2).all(-1)
        off=~np.eye(20,dtype=bool).repeat(2,axis=1)
        variants.append(dict(both=float(ok.mean()),both_seeds=ok.mean(1).tolist(),
            quartet=float(mate.mean()),both_accepted=float((ok&commit).mean()),
            changed=float(changed[:,ids,focus].mean()),spill=float(changed[:,off].mean())))
    base=acc[:,0]
    chosen=conf[:,0]
    return dict(base=float(base.mean()),accepted=float(chosen.mean()),
                accepted_correct=float((base&chosen).mean()),
                precision=float((base&chosen).sum()/chosen.sum()) if chosen.any() else None,
                default=variants[0],reverse=variants[1])


def summarize(ev):
    out={}
    for name in ['A','B','Q','warm_A']:
        if name not in ev: continue
        d=int(ev[name+'_width'])
        out[name]={k:compare_change(ev[name],d,60*j) for j,k in enumerate(NAMES)}
        out[name]['width']=d
        out[name]['active']=float(ev[name+'_active'][:,120:180].mean()/d)
        out[name]['ask']=float(ev[name+'_ask'].mean()/d)
    for prefix in ('','direct_','warm_'):
        if prefix+'ix' not in ev: continue
        ix,top,gap=[ev[prefix+k] for k in ('ix','top','gap')]
        row={k:score_choices(ix,top,gap,60*j) for j,k in enumerate(NAMES)}
        silent=((top<.32)|(gap<.08)|(ix<0))
        row['false_near']=float(1-silent[:,0,180:200].mean())
        row['false_far']=float(1-silent[:,0,200:220].mean())
        out[prefix+'choice']=row
    return out


def line(tag,r):
    def pr(x):
        return '   -   ' if x is None else f'{100*x:6.2f} '
    fields=[]
    for k in ['original','near','casual']:
        fields.append(r['A'][k]['local'] if 'A' in r else None)
    fields+=[r['A']['casual'][f] if 'A' in r else None for f in ('reverse','target','near','far')]
    fields+=[r['B']['casual']['local'] if 'B' in r else None,
             r['Q']['casual']['local'] if 'Q' in r else None]
    for k in ['original','near','casual']:
        fields.append(r['choice'][k]['default']['both'] if 'choice' in r else None)
    fields+=[r['choice']['casual']['default']['spill'] if 'choice' in r else None,
             r['choice']['false_near'] if 'choice' in r else None,
             r['choice']['false_far'] if 'choice' in r else None]
    print(f'{tag:13}', ''.join(pr(x) for x in fields),flush=True)


def main(out,tags,partial=False):
    folder=out/'evidence'
    folder.mkdir(exist_ok=True)
    print('tag          exact near casual reverse | self near far | B Q |  both: exact near casual |spill | FP_near far')
    bank=Bank()
    report={}
    for tag in tags:
        if tag in ('nn81','nn512'):
            scores=nearest((bank.narrow if tag=='nn81' else bank.raw).numpy())
            ix,top,gap=decide(scores)
            ev=dict(ix=ix,top=top,gap=gap)
        else:
            p=out/(tag+'.npz')
            if not p.exists() and partial: continue
            ev=to_evidence(p)
        save_ev(folder,tag,ev)
        report[tag]=summarize(ev)
        line(tag,report[tag])
    if not partial: save(out/'metrics.json',report)
    return report


if __name__=='__main__':
    from run35 import SPECS
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    main(a.out,[*SPECS,'old32','old64','nn81','nn512'],a.partial)
