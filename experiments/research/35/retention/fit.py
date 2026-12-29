"""One pass per continuation, no retained training examples in any network."""
import sys,hashlib,time,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from long import run as old
from corpus35 import t,np,ROOT,R,json,save,digest,Bank,histories,SEEDS
from overlap35 import make,DEFAULT_RIDGE

TAGS=('rls_dual','rls_half','rls_linear')
MODELS=old.TAGS+TAGS
CHECKS=(('zero',0),('ABAB',200),('ABAB',400),('BABA',200),('BABA',400))
REF=ROOT/'long/evidence.npz'

def conflicts(idx):
    data=json.loads((R/'28/corpus.json').read_text())
    x,y=[[r['user'] for r in data[s]] for s in 'AB']
    assert len(set(x))==len(set(y))==100
    _,a,b=np.intersect1d(x,y,return_indices=True)
    pair=np.stack([a,100+b])
    mask=idx[a]!=idx[100+b]
    assert len(a)==79 and mask.sum()==60
    return pair[:,mask]

def state(net):
    return tuple(hashlib.sha256(memoryview(getattr(net,k).numpy())).digest()
                 for k in ('m','weights','decoder','P') if hasattr(net,k))

def first_world(net):
    out=copy.copy(net)
    out.batch=1
    for key in ('m','weights','decoder','P'):
        if hasattr(net,key):
            setattr(out,key,getattr(net,key)[:1])
    return out

@t.no_grad()
def fit(tag,seed,bank,raw,unique,first,idx,twins):
    rls=tag in TAGS
    net=make(tag,seed,21) if rls else old.build(tag,seed)
    if rls:
        assert net.P.shape==(21,1024,1024) and net.ridge==DEFAULT_RIDGE
    oldcode=bank.project(seed,1024,wide=True)
    for row in histories(seed)[0][:net.batch].transpose(1,0,2):
        net.observe(oldcode[row[:,0,None]],oldcode[220+row[:,1,None]])
    later=old.project(raw,net.spec,seed).reshape(200,2,-1)
    assert t.equal(later[:,1],later[first,1][idx-60])
    assert t.equal(later[twins[0],0],later[twins[1],0])
    replies=net.c.content(t.cat((oldcode[220:],later[first,1]),0))
    assert t.unique(replies,dim=0).size(0)==187
    fixed=np.random.default_rng(35219+seed).permutation(60)
    extra=60+np.random.default_rng(35689+seed).permutation(127)
    obs=[]
    def collect(model,seq):
        assert model.turn==60+len(seq)
        ids=np.r_[fixed,extra[np.isin(extra,idx[seq])]]
        assert len(ids)==(187 if len(seq) else 60)
        seen=np.isin(unique,seq)
        assert int(seen.sum())==(42 if len(seq) else 0)
        before=state(model)
        row=old.read(model,oldcode[old.QUERIES],replies,ids,later[unique,0],seen,False) if rls else {}
        base=first_world(model)
        codes=oldcode[old.QUERIES]
        out=base.ask(codes[None],replies[ids])
        ix=old.decide(out,ids)[0][0]
        if rls:
            assert np.array_equal(ix,row['ix'][1,0])
        else:
            row['baseline']=ix
        tied=np.full(60,-2,'int16')
        accepted=np.zeros(60,bool)
        check=np.full(42,-2,'int16')
        if len(seq):
            out=base.ask(later[unique,0][None],replies[ids])
            check=old.decide(out,ids)[0][0]
            out=base.ask(later[twins[0],0][None],replies[ids])
            choice,gate,_=old.decide(out,ids)
            tied,accepted=choice[0],gate[0]
        if rls:
            assert np.array_equal(check,row['new'])
        else:
            row['new']=check
        assert before==state(model)
        row.update(conflict=tied,accepted=accepted)
        obs.append(row)
    collect(net,np.empty(0,int))
    for offset in (0,100):
        model=net.clone() if offset==0 else net
        seq=(np.arange(400)+offset)%200
        for i,j in enumerate(seq,1):
            x,y=later[j][:,None,None,:].expand(-1,model.batch,-1,-1)
            model.observe(x,y)
            if i in (200,400):
                collect(model,seq[:i])
        del model
    return {k:np.stack([x[k] for x in obs]) for k in obs[0]}

def main():
    start=time.monotonic()
    bank=Bank()
    (_,raw),unique=old.extra()
    first,idx=old.catalog()
    twins=conflicts(idx)
    out={}
    for tag in MODELS:
        rows=[]
        for seed in SEEDS:
            rows.append(fit(tag,seed,bank,raw,unique,first,idx,twins))
            print(tag,seed,round(time.monotonic()-start,1),'s',flush=True)
        out[tag]={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    data={k:np.stack([out[tag][k] for tag in TAGS]) for k in ('A','B','ix','gate','gap')}
    data.update({k:np.stack([out[tag][k] for tag in MODELS]) for k in ('new','conflict','accepted')})
    data.update(baseline=np.stack([out[tag]['baseline'] for tag in old.TAGS]),
                tags=TAGS,models=MODELS,seeds=SEEDS,checks=CHECKS,unique=unique,reply_id=idx,
                conflict_rows=twins,ridge=DEFAULT_RIDGE)
    path=HERE/'evidence.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==set(data)
            for k,v in data.items():
                assert np.array_equal(z[k],v),k
        print('Exact rerun match')
    else:
        tmp=path.with_suffix('.part')
        with tmp.open('xb') as f: np.savez_compressed(f,**data)
        tmp.rename(path)
    files=[ROOT/f for f in ('network35.py','route35.py','overlap35.py','corpus35.py','run35.py',
             'frozen.npz','probes.tsv','unknown.tsv','delay/delay.py','long/run.py',
             'retention/PLAN.md','retention/fit.py')]
    files.extend(R/f for f in ('34/material.json','30/results/projection.pt','28/results/encoded.npz',
                                '28/results/environment.json','28/corpus.json'))
    save(HERE/'inputs.json',dict(files={str(f.relative_to(R)):digest(f) for f in files},
         python=sys.version.split()[0],torch=t.__version__,numpy=np.__version__))

if __name__=='__main__':
    main()
