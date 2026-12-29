"""Offline continuation of 35. One Python process, one compute thread."""
import sys, os, hashlib, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',NUMEXPR_NUM_THREADS='1')
from corpus35 import (t,np,R,ROOT,IX,TARGET,SEEDS,NAMES,json,digest,save,entrance,
                      Bank,histories,texts)
from run35 import SPECS,train
from network35 import Circuit,Network,project
from dataclasses import replace

t.set_num_interop_threads(1)
assert t.get_num_threads()==t.get_num_interop_threads()==1
STEPS=(8,40,100,200,400)
ARMS=('flow','learn','quarter')
TAGS=('main','wide')
QUERIES=np.concatenate([TARGET+60*i for i in range(3)])
PAIR=np.tile(np.repeat(np.arange(20),2),3)
N=len(PAIR)
CACHE=R/'28/results/encoded.npz'

def extra():
    data=json.loads((R/'28/corpus.json').read_text())
    qa=np.array([[[r['user'],r['reply']] for r in data[k]] for k in 'AB'])
    assert qa.shape==(2,100,2) and not set(qa.flatten())&set(texts())
    token=hashlib.sha256(json.dumps(qa.tolist(),ensure_ascii=False).encode()).hexdigest()
    with np.load(CACHE,allow_pickle=False) as z:
        v=z['emb']
        assert z['token'].item()==token and v.shape==(2,100,2,512)
    meta=json.loads((R/'28/results/environment.json').read_text())
    assert hashlib.sha256(v.tobytes()).hexdigest()==meta['checksums']['embeddings']
    assert v.dtype==np.float32 and np.allclose(np.linalg.norm(v,axis=-1),1)
    pairs=qa.reshape(200,2)
    unique=np.flatnonzero([all((pairs[:,j]==row[j]).sum()==1 for j in range(2)) for row in pairs])
    assert len(unique)==42 and len(set(map(tuple,pairs)))==181
    return entrance(t.from_numpy(v.reshape(-1,512))),unique

def choose(out,perm):
    top=out.scores.topk(2,dim=-1)
    assert t.isfinite(out.scores).all()
    best=np.where((top.values[...,0]-top.values[...,1]).numpy()>1e-6,
                  perm[top.indices[...,0].numpy()],-1)
    return best.astype('int8'),(out.choice>=0).numpy()

def read(net,old,candidates,perm,new,fresh,pnew,cold):
    # Each query branches independently. No labels enter the network.
    start=net.turn
    ds,ids,accepted=[],[],[]
    for q in old.split(24):
        out=net.ask(q[None].expand(net.batch,-1,-1),candidates,cold=cold)
        ds.append((out.A[1:]!=out.A[:1]).sum(-1).numpy().astype('uint16'))
        choices,gate=choose(out,perm)
        ids.append(choices)
        accepted.append(gate)
    # Only the unchanged world needs to read new probes.
    base=Network(net.c)
    base.m,base.weights,base.decoder=net.m[:1],net.weights[:1],net.decoder[:1]
    base.turn=net.turn
    selected=choose(base.ask(new[None],fresh,cold=cold),pnew)[0][0]
    assert start==net.turn
    ix=np.hstack(ids)
    gate=np.hstack(accepted)
    focus=np.arange(N)
    worlds=np.stack([np.zeros(N,int),1+PAIR])
    return dict(delta=np.hstack(ds),ix=ix[worlds,focus],gate=gate[worlds,focus],
                new=selected,spill=((ix[1:]!=ix[0]) & (np.arange(20)[:,None]!=PAIR)).sum(0).astype('uint8'))

def signature(net):
    return hashlib.sha256(net.m.numpy().tobytes()).hexdigest()

@t.no_grad()
def experiment(tag,seed,bank,extras,unique):
    spec=SPECS[tag]
    c=Circuit(spec,seed)
    old=project(bank.wide if spec.wide else bank.narrow,spec,seed)
    later=project(extras[int(spec.wide)],spec,seed).reshape(200,2,-1)
    h,_=histories(seed)
    trained,_=train(c,old,h[:21])
    perm=np.random.default_rng(35219+seed).permutation(60)
    pnew=np.random.default_rng(35941+seed).permutation(42)
    args=old[QUERIES],c.content(old[220:][perm]),perm,later[unique,0],c.content(later[unique,1][pnew]),pnew
    assert len(t.unique(args[1],dim=0))==60 and len(t.unique(args[4],dim=0))==42
    def collect(net):
        return [read(net,*args,cold=cold) for cold in (True,False)]
    root=collect(trained)
    rows=root.copy()
    for first in (0,1):
        feed=(first*100+np.arange(400))%200
        checks={}
        for arm in ARMS:
            net=trained.clone()
            if arm=='quarter':
                net.spec=replace(spec,eta=spec.eta*.25,read_eta=spec.read_eta*.25)
            for i,k in enumerate(feed,1):
                q,r=later[k][:,None,None,:].expand(-1,21,-1,-1)
                net.observe(q,r,learn=arm!='flow')
                if i not in STEPS: continue
                assert net.turn==60+i
                assert checks.setdefault(i,signature(net))==signature(net)
                if arm=='flow':
                    assert t.equal(net.weights,trained.weights) and t.equal(net.decoder,trained.decoder)
                pair=collect(net)
                if arm=='flow':
                    assert all(np.array_equal(v,root[0][key]) for key,v in pair[0].items())
                rows.extend(pair)
    return {key:np.stack([r[key] for r in rows]) for key in rows[0]}

def keys():
    yield 'zero','base',0
    for order in ('ABAB','BABA'):
        for arm in ARMS:
            for step in STEPS:
                yield order,arm,step

def main():
    started=time.monotonic()
    bank=Bank()
    extras,unique=extra()
    chunks=[]
    for tag in TAGS:
        for seed in SEEDS:
            chunks.append(experiment(tag,seed,bank,extras,unique))
            print(tag,seed,round(time.monotonic()-started,1),'s',flush=True)
    arrays={k:np.stack([row[k] for row in chunks]).reshape(len(TAGS),len(SEEDS),len(list(keys())),2,*chunks[0][k].shape[1:])
            for k in chunks[0]}
    arrays.update(unique=unique,seeds=SEEDS,models=TAGS,keys=np.array(list(keys())),reads=['cold','warm'])
    path=HERE/'evidence.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==set(arrays)
            for k,v in arrays.items():
                assert np.array_equal(z[k],v),k
        print('Exact rerun match')
    else:
        with path.with_suffix('.part').open('xb') as f:
            np.savez_compressed(f,**arrays)
        path.with_suffix('.part').rename(path)
    files=[ROOT/n for n in ('network35.py','corpus35.py','run35.py','frozen.npz','unknown.tsv','probes.tsv')]
    files.extend([R/'34/material.json',R/'30/results/projection.pt',R/'28/corpus.json',CACHE,
                  R/'28/results/environment.json',HERE/'PLAN.md',HERE/'delay.py'])
    save(HERE/'inputs.json',dict(files={str(p.relative_to(R)):digest(p) for p in files},
         python=sys.version.split()[0],torch=t.__version__,numpy=np.__version__))

if __name__=='__main__':
    main()
