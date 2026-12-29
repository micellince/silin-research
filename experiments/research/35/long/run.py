"""A candidate-set intervention on the two-port models, using only synthetic data."""
import sys,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'delay'))
from delay import extra,SEEDS,ROOT,R,t,np,json,digest,save,Bank,histories,PAIR,QUERIES
from route35 import build,Dual
from network35 import project

TAGS=('dual','pair')
ARMS=('learn','flow')
STEPS=(8,40,100,200,400)
READ=('warm','cold')
BANKS=('fixed','growing')
FOCUS=(np.stack([PAIR*0,1+PAIR]),np.arange(120))

def keys():
    yield 'zero','base',0
    for order in ('ABAB','BABA'):
        for arm in ARMS:
            for n in STEPS:
                yield order,arm,n

def catalog():
    data=json.loads((R/'28/corpus.json').read_text())
    texts=[row['reply'] for k in 'AB' for row in data[k]]
    names,first,ids=np.unique(texts,return_index=True,return_inverse=True)
    assert len(names)==127 and np.array_equal(names[ids],texts)
    return first,ids+60

def decide(out,ids):
    assert t.isfinite(out.scores).all()
    best=out.scores.argmax(-1).numpy()
    ix=np.where(out.margin.numpy()>1e-6,ids[best],-1).astype('int16')
    gate=(out.choice>=0).numpy()
    assert (out.choice.numpy()[gate]==best[gate]).all()
    return ix,gate,out.margin.numpy()

def read(net,codes,replies,ids,new,seen,cold):
    """Two libraries read the exact same A and B. No writes or cross-world pooling."""
    assert net.batch==21 and len(ids)>=60 and set(ids[:60])==set(range(60))
    cand=replies[ids]
    ds,bs,chosen,passed,margin=[],[],[],[],[]
    turn=net.turn
    for q in codes.split(24):
        p=net.predict(q[None].expand(21,-1,-1),cold=cold)
        old=net.decode(p,cand[:60])
        full=old if len(ids)==60 else net.decode(p,cand)
        assert t.equal(old.B,full.B) and t.equal(old.A,full.A)
        assert t.allclose(old.scores,full.scores[...,:60],atol=2e-6,rtol=0)
        ds.append((old.A[1:]!=old.A[0]).sum(-1).numpy().astype('uint16'))
        bs.append((old.B[1:]!=old.B[0]).sum(-1).numpy().astype('uint16'))
        parts=[decide(out,ids) for out in (old,full)]
        for dst,values in zip((chosen,passed,margin),zip(*parts)):
            dst.append(np.stack(values))
    picks=np.concatenate(chosen,-1)
    assert ((picks[1]==picks[0])|(picks[1]>=60)|(picks[1]==-1)).all()
    # The external raw-query check needs only the baseline world; unseen rows stay -2.
    now=np.full(42,-2,'int16')
    if seen.any():
        base=Dual(net.c)
        base.m,base.weights,base.decoder=net.m[:1],net.weights[:1],net.decoder[:1]
        base.turn=turn
        ans=base.ask(new[seen][None],cand,cold=cold)
        now[seen]=np.where(ans.margin[0].numpy()>1e-6,ids[ans.scores[0].argmax(-1).numpy()],-1)
    assert net.turn==turn
    return dict(A=np.hstack(ds),B=np.hstack(bs),ix=picks,
                gate=np.concatenate(passed,-1)[:,FOCUS[0],FOCUS[1]],
                gap=np.concatenate(margin,-1)[:,FOCUS[0],FOCUS[1]],new=now)

def snapshot(net):
    return tuple(hashlib.sha256(x.numpy().tobytes()).digest()
                 for x in (net.m,net.weights,net.decoder))

@t.no_grad()
def simulate(tag,seed,bank,raw,unique,first,idx):
    net=build(tag,seed,21)
    h=histories(seed)[0][:21]
    codes=bank.project(seed,1024,wide=True)
    for row in h.transpose(1,0,2):
        net.observe(codes[row[:,0,None]],codes[220+row[:,1,None]])
    later=project(raw,net.spec,seed).reshape(200,2,-1)
    assert t.equal(later[:,1],later[first,1][idx-60])
    replies=net.c.content(t.cat((codes[220:],later[first,1]),0))
    assert t.unique(replies,dim=0).size(0)==187
    fixed=np.random.default_rng(35219+seed).permutation(60)
    more=60+np.random.default_rng(35689+seed).permutation(127)
    def both(model,prefix):
        ids=np.r_[fixed,more[np.isin(more,idx[prefix])]]
        assert set(ids[60:])==set(idx[prefix]) and len(set(ids))==len(ids)
        before=snapshot(model)
        pair=[read(model,codes[QUERIES],replies,ids,later[unique,0],np.isin(unique,prefix),cold)
              for cold in (False,True)]
        assert before==snapshot(model)
        if tag=='pair':
            for k in ('B','ix','gate','gap','new'):
                assert np.array_equal(pair[0][k],pair[1][k]),k
        return pair
    start=both(net,np.empty(0,int))
    rows=start.copy()
    for offset in (0,100):
        stream=(np.arange(400)+offset)%200
        states={}
        for arm in ARMS:
            model=net.clone()
            for i,item in enumerate(stream,1):
                q,r=later[item][:,None,None,:].expand(-1,21,-1,-1)
                model.observe(q,r,learn=arm=='learn')
                if i not in STEPS: continue
                assert model.turn==60+i
                stamp=snapshot(model)
                assert states.setdefault(i,stamp[0])==stamp[0]
                pair=both(model,stream[:i])
                if arm=='flow':
                    assert stamp[1:]==snapshot(net)[1:]
                    assert all(np.array_equal(pair[1][k],start[1][k]) for k in ('A','B'))
                    assert all(np.array_equal(pair[1][k][0],start[1][k][0]) for k in ('ix','gate','gap'))
                rows.extend(pair)
    return {k:np.stack([r[k] for r in rows]) for k in start[0]}

def main():
    start=time.monotonic()
    bank=Bank()
    (_,raw),unique=extra()
    first,idx=catalog()
    samples=[]
    for tag in TAGS:
        for seed in SEEDS:
            samples.append(simulate(tag,seed,bank,raw,unique,first,idx))
            print(tag,seed,round(time.monotonic()-start,1),'s',flush=True)
    data={k:np.stack([x[k] for x in samples]).reshape(2,5,len(list(keys())),2,*v.shape[1:])
          for k,v in samples[0].items()}
    data.update(unique=unique,reply_id=idx,models=TAGS,seeds=SEEDS,reads=READ,banks=BANKS,
                keys=np.array(list(keys())))
    path=HERE/'evidence.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==set(data)
            for k,v in data.items():
                assert np.array_equal(v,z[k]),k
        print('Exact rerun match')
    else:
        tmp=path.with_suffix('.part')
        with tmp.open('xb') as f:
            np.savez_compressed(f,**data)
        tmp.rename(path)
    files=[ROOT/f for f in ('network35.py','route35.py','run35.py','corpus35.py','frozen.npz',
                           'probes.tsv','unknown.tsv','delay/delay.py','long/PLAN.md','long/run.py')]
    files.extend(R/f for f in ('34/material.json','30/results/projection.pt','28/results/encoded.npz',
                                '28/results/environment.json','28/corpus.json'))
    save(HERE/'inputs.json',dict(files={str(f.relative_to(R)):digest(f) for f in files},
         torch=t.__version__,numpy=np.__version__,python=sys.version.split()[0]))

if __name__=='__main__':
    main()
