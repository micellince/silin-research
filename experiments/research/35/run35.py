"""Run the full predictor and save traces before evaluating any labels."""
from dataclasses import asdict, replace
import argparse, time
from network35 import Spec, Circuit, Network, project
from corpus35 import (np,t,ROOT,R,OUT,SEEDS,Path,json,save,pack,digest,
                      Bank,histories,CACHE,IX)

BASE=Spec()
SPECS={
    'main': BASE,
    'same_theta': replace(BASE,spread=0.),
    'same_decay': replace(BASE,multi_decay=False),
    'low': replace(BASE,theta=.30,spread=0.),
    'high': replace(BASE,theta=.54,spread=0.),
    'no_state': replace(BASE,recurrent=False),
    'no_edges': replace(BASE,sparse=False),
    'no_update': replace(BASE,learn_predictor=False,learn_decoder=False),
    'n256': replace(BASE,width=256),
    'n768': replace(BASE,width=768),
    'n4096': replace(BASE,width=4096),
    'wide': replace(BASE,wide=True),
}


def locked():
    files=[ROOT/f for f in ('PLAN.md','probes.tsv','unknown.tsv','corpus35.py',
             'network35.py','run35.py','legacy35.py','frozen.npz')]
    files+=[R/'34/material.json',R/'30/results/projection.pt',R/'28/lab.py',
            R/'30/model.py',R/'33/box33.py']
    return {str(p.relative_to(R)):digest(p) for p in files}


def seal(out):
    out.mkdir(exist_ok=True,parents=True)
    save(out/'inputs.json',dict(files=locked(),models={k:asdict(s) for k,s in SPECS.items()}))


@t.no_grad()
def train(circuit,codes,streams):
    ids=t.as_tensor(streams,dtype=t.long)
    obj=Network(circuit,batch=len(streams))
    logs=[]
    for step in range(ids.size(1)):
        q,r=ids[:,step:step+1].unbind(-1)
        obs=obj.observe(codes[q],codes[220+r])
        logs.append(obs['surprise'])
    return obj,t.cat(logs,1)


@t.no_grad()
def probe(net,test,contents,cold):
    # Bound peak allocation. Probes all branch from the exact same state.
    cap=max(1,524288//(net.spec.width*net.batch))
    parts=[]
    for q in test.split(cap,0):
        obs=net.ask(q.unsqueeze(0).expand(net.batch,-1,-1),contents,cold=cold)
        parts.append([obs.A.to(t.int8),obs.B.to(t.int8),obs.Q.to(t.int8),obs.scores])
    return {key:t.cat(seq,1).numpy() for key,seq in zip(('A','B','Q','scores'),zip(*parts))}


def run(tag,out):
    spec=SPECS[tag]
    path=out/(tag+'.npz')
    if path.exists():
        raise FileExistsError(path)
    bank=Bank()
    allrows=[]
    started=time.monotonic()
    for seed in SEEDS:
        c=Circuit(spec,seed)
        codes=project(bank.wide if spec.wide else bank.narrow,spec,seed)
        # Candidate order is deliberately independent of all experimental arms.
        perm=np.random.default_rng(35219+seed).permutation(60)
        contents=c.content(codes[220:][perm])
        h,_=histories(seed)
        chunks=[]
        count=min(61,16384//spec.width)
        for start in range(0,len(h),count):
            net,errors=train(c,codes,h[start:start+count])
            row=probe(net,codes[:220],contents,True)
            # Reorder ONLY for scoring, after predictions are already fixed.
            row['scores']=row['scores'][...,np.argsort(perm)]
            row['surprise']=errors.numpy()
            if tag in ('main','wide'):
                live=probe(net,codes[:220],contents,False)
                row['warm_A']=live['A']
                row['warm_scores']=live['scores'][...,np.argsort(perm)]
            chunks.append(row)
        seedrows={k:np.concatenate([x[k] for x in chunks],0) for k in chunks[0]}
        for k in ('A','B','Q','warm_A'):
            if k in seedrows: seedrows[k]=pack(seedrows[k])
        seedrows['key']=contents[np.argsort(perm)].to(t.int8).numpy()
        allrows.append(seedrows)
        print(tag,seed,round(time.monotonic()-started,2),flush=True)
    traces={k:np.stack([row[k] for row in allrows],axis=(1 if k in ('A','B','Q','warm_A') else 0)) for k in allrows[0]}
    assert all(np.isfinite(v).all() for v in traces.values())
    if tag=='no_update':
        assert (traces['scores'][:,0:1]==traces['scores']).all()
    tmp=path.with_suffix('.part')
    with tmp.open('xb') as f:
        np.savez_compressed(f,**traces,spec=json.dumps(asdict(spec)),seeds=SEEDS)
    tmp.rename(path)
    print(tag,'elapsed',round(time.monotonic()-started,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('tags',nargs='+',choices=tuple(SPECS))
    args=p.parse_args()
    seal(args.out)
    for k in args.tags:
        run(k,args.out)
