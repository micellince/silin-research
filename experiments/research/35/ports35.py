"""Exploration and predeclared fresh transfer. Run from frozen vectors locally."""
from corpus35 import (np,t,ROOT,OUT,R,SEEDS,TARGET,Path,json,pack,IX,
                      Bank,entrance,digest,save,histories,texts,NAMES)
from route35 import CONFIG,build
from metrics35 import (decide,distances,LOOKUP,summarize,save_ev,nearest,TRUTH,
                       WORLDS,compare_change)
from diagnose35 import stats
from dataclasses import asdict
import argparse, time, sys

HOLD=ROOT/'challenge/fresh'
FILES={'material.json':'6ec7fa555908117896aef4253150b4ad30fb904f1f06f0e654696aa85d2d31cc',
       'probes.tsv':'d377c914385fb0d70429dafb2f25a0333ff7dcb181942970a057f3faf2688c75',
       'unknown.tsv':'b3ae8d8da2b375ea4c3733ed64b3a7ec995db7445000251007ba2685ec4623cb'}
CACHE=ROOT/'holdout.npz'

def material():
    import unicodedata
    assert {p:digest(HOLD/p) for p in FILES}==FILES
    q,r=np.array(json.loads((HOLD/'material.json').read_text())).reshape(60,2).T
    def cols(name,n):
        a=np.array([line.split('\t') for line in (HOLD/name).read_text().splitlines()])
        assert a.shape==(n,2)
        return a.T.flatten()
    x=np.r_[q,cols('probes.tsv',60),cols('unknown.tsv',20),r]
    assert len(x)==280 and all(s.strip()==s and s for s in x)
    names=lambda seq:{unicodedata.normalize('NFKC',s) for s in seq}
    assert len(names(x))==280 and not names(x)&names(texts())
    return x

def encode(dest=CACHE):
    sys.path.insert(0,str(R/'28'))
    from lab import Encoder,CHECKS
    encoder=Encoder()
    x=material()
    raw=np.stack([encoder(s).numpy() for s in x])
    save_ev(dest.parent,dest.stem,dict(raw=raw,texts=x,checks=json.dumps(CHECKS)))

class Fresh(Bank):
    def __init__(self):
        with np.load(CACHE,allow_pickle=False) as z:
            assert np.array_equal(z['texts'],material())
            assert z['raw'].shape==(280,512) and np.isfinite(z['raw']).all()
            assert np.allclose(np.linalg.norm(z['raw'],axis=1),1.)
            with np.load(ROOT/'frozen.npz') as old:
                assert json.loads(z['checks'].item())==json.loads(old['checks'].item())
            self.raw=t.tensor(z['raw'],dtype=t.float32)
        self.narrow,self.wide=entrance(self.raw)

@t.no_grad()
def fit(bank,seed,tag,h):
    s=CONFIG[tag]
    net=build(tag,seed,len(h))
    codes=bank.project(seed,s.width,wide=s.wide)
    ids=t.tensor(h,dtype=t.long)
    errors=[]
    for row in ids.transpose(0,1).unbind(0):
        q,r=row.unbind(-1)
        # Called only with a pair of observations from one step.
        obs=net.observe(codes[q[:,None]],codes[220+r[:,None]])
        errors.append(obs['surprise'])
    return net,codes,t.cat(errors,1)

@t.no_grad()
def run_one(bank,seed,tag):
    h=histories(seed)[0]
    perm=np.random.default_rng(35219+seed).permutation(60)
    def batch(segment):
        net,codes,errors=fit(bank,seed,tag,segment)
        contents=net.c.content(codes[220:][perm])
        results=[]
        for probe in codes[:220].split(32):
            out=net.ask(probe[None].expand(net.batch,-1,-1),contents)
            results.append([out.A.to(t.int8),out.B.to(t.int8),out.scores,out.strength])
        a,b,s,r=[t.cat(group,1).numpy() for group in zip(*results)]
        return a,b,s[...,np.argsort(perm)],r,errors.numpy()
    chunks=[batch(h[i:i+16]) for i in range(0,len(h),16)]
    a,b,s,r,e=[np.concatenate(group) for group in zip(*chunks)]
    if tag=='untrained':
        assert not b.any() and not s.any()
    return pack(a),pack(b),s,r,e

def signal(ev,name,bits,d):
    assert bits.shape==(2,5,61,220,d//8)
    assert not (bits[0]&bits[1]).any()
    ev[name]=distances(bits)
    ev[name+'_width']=np.array(d)
    ev[name+'_active']=LOOKUP[bits[:,:,0]].sum(axis=(0,-1)).astype(np.int16)
    v=bits[:,:,0,120:180]
    changed=v^np.roll(v,6,axis=2)
    ev[name+'_ask']=LOOKUP[changed[0]|changed[1]].sum(-1).astype(np.int16)

def run(bank,tag):
    if tag in ('nn81','nn512'):
        raw=bank.raw if tag=='nn512' else bank.narrow
        ix,top,gap=decide(nearest(raw.numpy()))
        return dict(ix=ix,top=top,gap=gap)
    if tag=='counter':
        from alternate.count35 import simulate
        a,s=zip(*(simulate(bank,seed,'widepair1024') for seed in SEEDS))
        ix,top,gap=decide(np.stack(s))
        ev=dict(ix=ix,top=top,gap=gap)
        signal(ev,'A',np.stack(a,1),256)
        return ev
    if tag=='old_live':
        from run35 import train,probe,SPECS
        from network35 import Circuit
        rows=[]
        for seed in SEEDS:
            c=Circuit(SPECS['wide'],seed)
            codes=bank.project(seed,1024,wide=True)
            h=histories(seed)[0]
            perm=np.random.default_rng(35219+seed).permutation(60)
            contents=c.content(codes[220:][perm])
            chunks=[]
            for i in range(0,61,16):
                net,_=train(c,codes,h[i:i+16])
                chunks.append(probe(net,codes[:220],contents,False))
            rows.append((pack(np.concatenate([x['A'] for x in chunks])),
                         np.concatenate([x['scores'] for x in chunks])[...,np.argsort(perm)]))
        bits,scores=zip(*rows)
        ix,top,gap=decide(np.stack(scores))
        ev=dict(ix=ix,top=top,gap=gap)
        signal(ev,'A',np.stack(bits,1),1024)
        return ev
    samples=[run_one(bank,seed,tag) for seed in SEEDS]
    a,b,s,r,e=zip(*samples)
    ix,top,gap=decide(np.stack(s))
    ev=dict(ix=ix,top=top,gap=gap,strength=np.stack(r),surprise=np.stack(e))
    signal(ev,'A',np.stack(a,1),1024)
    signal(ev,'B',np.stack(b,1),256)
    return ev

def read_ev(folder,tag):
    with np.load(folder/(tag+'.npz'),allow_pickle=False) as z:
        return dict(z)

def summary(ev):
    r=summarize(ev)
    r['detail']={name:stats(ev['ix'],ev['top'],ev['gap'],offset*60)
                 for offset,name in enumerate(NAMES)}
    return r

def output_line(tag,r):
    fields=[r[key]['casual']['local'] if key in r else None for key in ('A','B')]
    fields.extend(r['detail']['casual'][k] for k in ('hit','both','four','eight','last','spill'))
    fields.extend([r['choice']['casual']['default']['both_accepted'],r['choice']['false_near'],
                   r['choice']['false_far']])
    def pct(x):
        return '   -  ' if x is None else f'{100*x:6.2f}'
    print(tag.ljust(11),' '.join(map(pct,fields)),flush=True)

ALL=(*CONFIG,'old_live','counter','nn81','nn512')
def suite(bank,folder,tags,verify=False):
    folder.mkdir(parents=True,exist_ok=True)
    rows={}
    print('tag         A      B      hit    both   four   eight  last   spill  gate2  FPnear FPfar')
    for tag in tags:
        ev=read_ev(folder,tag) if verify else run(bank,tag)
        save_ev(folder,tag,ev)
        r=summary(ev)
        rows[tag]=r
        output_line(tag,r)
    if tuple(tags)==ALL: save(folder/'results.json',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT/'ports')
    p.add_argument('--verify',action='store_true')
    p.add_argument('tags',nargs='*')
    args=p.parse_args()
    suite(Bank(),args.out,args.tags or ALL,args.verify)
