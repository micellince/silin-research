"""Separate the time at which a cue was observed from the signal it carried."""
import argparse
import collections
import json
import sys
import unicodedata
from pathlib import Path
from corpus35 import SEEDS, ROOT, R, OUT, np, t, digest, save, Bank, texts, entrance
from mixed35 import OPEN, FILL_Q, FILL_A, cues, save_ev
from revisit35 import stories, observations, ContextShift, Individual, normalize
from network35 import project

FOLDER=OUT/'cue'
CACHE=ROOT/'wording/frozen.npz'
FORMS=('axis256','content256','input1024','embedding512','characters')
LIMITS=(.5,.25,0.)
TRIALS=('right_away','insert1','insert2','insert20','collision','genuine','new_question')


def wording():
    lines=(CACHE.parent/'cues.tsv').read_text().splitlines()
    w=np.array([line.split('\t') for line in lines])
    assert w.shape==(40,3)
    assert all(x and x.strip()==x for x in w.flat)
    assert len({unicodedata.normalize('NFKC',x) for x in w.flat})==120
    with np.load(ROOT/'context/cues.npz',allow_pickle=False) as orig:
        assert not set(w.flat)&set(orig['texts'])
    return w.flatten()


def encode():
    sys.path.insert(0,str(R/'28'))
    from lab import Encoder,CHECKS
    enc=Encoder()
    rows=wording()
    z=np.stack([enc(x).numpy() for x in rows])
    save_ev(CACHE.parent,CACHE.stem,dict(raw=z,texts=rows,checks=json.dumps(CHECKS)))


def char_margin(data,ref):
    """No color lexicon or special stop words. Sparse Unicode count control."""
    def dot(x,y):
        return sum(n*y[c] for c,n in x.items())
    def cos(x,y):
        return dot(x,y)/np.sqrt(dot(x,x)*dot(y,y))
    a,b=map(collections.Counter,ref)
    ratio=1.-cos(a,b)
    assert ratio>1.e-8
    return np.array([(cos(x,b)-cos(x,a))/ratio for x in map(collections.Counter,data)])


def margin(e,items):
    v=normalize(e.double())
    u=normalize(t.stack([v[j].mean(0) for j in items]))
    ratio=1.-(u[0]*u[1]).sum()
    assert float(ratio)>1.e-8
    return ((v@u[1]-v@u[0])/ratio).numpy()


def signs(values,limit):
    return np.where(np.abs(values)>=max(1.e-9,limit),np.sign(values),0).astype('i1')


def learn(x,y,axis):
    # Choose a repeated question with the most balanced evidence. The
    # artificial OPEN identifier and positive/negative labels are invisible.
    pools={}
    for i,row in enumerate(x.to(t.int8).numpy()):
        k=row.tobytes()
        d=axis.cue([y[i]])
        if d: pools.setdefault(k,{-1:[],1:[]})[d].append(i)
    candidates=sorted(((min(map(len,p.values())),key) for key,p in pools.items()),reverse=True)
    assert candidates[0][0]>=4 and (len(candidates)==1 or candidates[0][0]>candidates[1][0])
    groups=list(pools[candidates[0][1]].values())
    return x[groups[0][0]],groups


def retain(key, history):
    # Each occurrence of the same prompt replaces the previous choice,
    # including receiving a zero. Nothing else preserves a time window.
    active=0
    for prompt,choice in history:
        if t.equal(prompt,key): active=choice
    return active


def data():
    with np.load(CACHE,allow_pickle=False) as z, np.load(ROOT/'context/cues.npz') as orig:
        assert np.array_equal(z['texts'],wording())
        assert json.loads(z['checks'].item())==json.loads(orig['checks'].item())
        assert z['raw'].shape==(120,512) and np.isfinite(z['raw']).all()
        assert np.allclose(np.linalg.norm(z['raw'],axis=1),1.)
        rows=np.r_[texts(),orig['texts'],z['texts']]
        raw=t.tensor(np.concatenate((orig['raw'],z['raw'])),dtype=t.float32)
    wide=t.cat([Bank().wide,entrance(raw)[1]])
    assert len(rows)==len(wide)==412
    return rows,wide


@t.no_grad()
def measure(seed,rows,wide):
    story=stories(seed,0,0)[0][0,:80]
    p=Individual(seed)
    z=project(wide,p.net.spec,seed)
    x,y=observations(z,story)
    response=p.reply_codes(y)
    axis=ContextShift.fit(x,response)
    key,groups=learn(x,response,axis)
    assert t.equal(key,z[OPEN])
    # Only after fitting, recover the corresponding raw observations to do
    # the controls at the three earlier stages. They never train the axis.
    index=np.stack((cues(0,0)[story[:,1]],220+story[:,2]),1).flatten()
    assert np.array_equal(y.numpy(),z[index].numpy())
    refs=[]
    for g in groups:
        observed=np.unique(index[g])
        assert len(observed)==1
        refs.append(int(observed[0]))
    assert set(refs)==set(cues(0,0))
    bits=p.reply_codes(z)
    assert t.equal(bits[index],response)
    ids=[[j] for j in refs]
    raw=np.stack([margin(m,ids) for m in (bits,z,wide)]+[char_margin(rows,rows[refs])])
    original=((bits@axis.axis)-axis.origin).numpy()/axis.half
    # The reference trigger sees the single answer under test, not an
    # unrelated second chance from an older, correctly recognized trigger.
    baseline=np.array([axis.cue([b]) for b in bits],dtype='i1')
    assert np.array_equal(signs(original,.5),baseline)
    # The fitted axis projects raw trits. The cosine control additionally
    # normalizes their lengths. Their thresholds need not agree.
    orientation=baseline[cues(0,0)]
    assert np.array_equal(orientation,np.array([-1,1])*orientation[1]) and orientation[0]
    # Put the two historical alternatives in the same order across seeds.
    # The test columns are still unseen by the readouts.
    e=np.concatenate([original[None,-120:],raw[:,-120:]])*int(orientation[1])
    assert np.array_equal(signs(e[0],.5),baseline[-120:]*orientation[1])
    cases=[]
    for side,ref in enumerate(cues(0,0)):
        other=cues(0,0)[1-side]
        first=[(OPEN,ref)]
        variants=[first+[(FILL_Q,FILL_A)]*n for n in (0,1,2,20)]
        variants.extend((first+[(FILL_Q,other)],first+[(OPEN,other)],[(FILL_Q,ref)]))
        for events in variants:
            recent=[bits[j] for i,j in events[-2:]]
            last_two=axis.cue(recent)
            by_key=retain(key,[(z[i],baseline[j]) for i,j in events])
            cases.append([last_two*orientation[1],by_key*orientation[1]])
        # An ambiguous reply on a known trigger must always clear a stale value.
        assert retain(key,[(key,orientation[side]),(key,0)])==0
    return e,np.array(cases,'i1').reshape(2,len(TRIALS),2),np.array(list(map(len,groups)))


def generate():
    rows,wide=data()
    return {name:np.stack(v) for name,v in zip(('margins','timing','support'),
                          zip(*(measure(s,rows,wide) for s in SEEDS)))}


def report(z):
    for line in (ROOT/'cue-plan.sha256').read_text().splitlines():
        expected,path=line.split('  ',1)
        assert digest(ROOT/path)==expected
    assert (z['support']==40).all() and z['support'].shape==(5,2)
    output={}
    truth=np.array([-1,1],dtype='i1')
    assert z['margins'].shape==(5,5,120) and np.isfinite(z['margins']).all()
    for i,form in enumerate(FORMS):
        rows=output[form]={}
        for limit in LIMITS:
            choices=signs(z['margins'][:,i,:],limit).reshape(5,40,3)
            r=rows[str(limit)]={}
            for j,name in enumerate(('simple','complex')):
                block=choices[:,20*j:20*(j+1),:2]
                ok=(block==truth)
                both=ok.all(2)
                r[name]=dict(pairs=int(both.sum()),correct=int(ok.sum()),
                    wrong=int(((~ok)&(block!=0)).sum()),skip=int((block==0).sum()),
                    seeds=both.sum(1).tolist(),by_pair=both.sum(0).tolist())
            unclear=choices[:,:,2]!=0
            r['unknown']=dict(wrong=int(unclear.sum()),by_row=unclear.sum(0).tolist())
    assert z['timing'].shape==(5,2,len(TRIALS),2)
    ts=output['time']={}
    for i,name in enumerate(TRIALS):
        expected=(truth if i<5 else -truth if i==5 else 0)
        v=z['timing'][:,:,i,:]
        hits=(v==np.broadcast_to(expected,(5,2))[:,:,None]).sum((0,1))
        ts[name]=dict(last_two=int(hits[0]),learned_trigger=int(hits[1]))
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=FOLDER)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--encode',action='store_true')
    args=parser.parse_args()
    if args.encode:
        encode()
        raise SystemExit
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.verify: save_ev(args.out,'evidence',generate())
    else: data()
    with np.load(args.out/'evidence.npz',allow_pickle=False) as z:
        d=report(dict(z))
        save(args.out/'scores.json',d)
    for key in FORMS:
        for thr,row in d[key].items():
            print(key,thr,*[tuple(row[c][k] for k in ('pairs','wrong','skip'))
                            for c in ('simple','complex')],row['unknown']['wrong'])
    print(d['time'])
