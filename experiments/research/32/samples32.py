"""Frozen snapshots. The decoder never sees dates, text, answer tags or hidden state."""
from relay32 import ROOT, DEFAULT, t
from experiment import (AXES, Data, STARTS, restore, encode, doubled, keys,
                        rollout, avg, np, json, digest, unit)
from material import examples
from probes import FILL
from lab import Encoder

R=ROOT.parent
OUT=ROOT/'results'
P=len(DEFAULT)
SHA='f27f0b6cec60de8b067dea8942e19c5dfaf5cf533267398fc2310490583e6234'
LAGS=(0,1,4,8)


def save(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def contents(items):
    return [[*r['choices'],r['now'],r['first']] for r in items]


def raw_bank(path,fields=('texts','raw')):
    with np.load(path) as z:
        a,b=fields
        return dict(zip(z[a].tolist(),t.from_numpy(z[b])))


def bundle(items,bank):
    return t.stack([t.stack([bank[s] for s in row]) for row in contents(items)])


def school():
    return bundle(examples(),raw_bank(R/'30/school.npz',('strings','emb')))


def blind(verify=False):
    assert digest(ROOT/'holdout.json')==SHA
    new=json.loads((ROOT/'holdout.json').read_text())
    old=json.loads((R/'31/new31.json').read_text())
    strings=sorted(sum(contents(new),[]))
    assert len(new)==32 and len(set(strings))==len(strings)==128
    assert not set(strings).intersection(sum(contents(old+examples()),[]))
    path=ROOT/'unseen.npz'
    if not path.exists() or verify:
        enc=Encoder()
        vecs=np.stack([enc(s).numpy() for s in strings])
        if not path.exists():
            np.savez_compressed(path,texts=strings,raw=vecs)
        else:
            with np.load(path) as z:
                assert np.array_equal(vecs,z['raw'])
    bank=raw_bank(path)
    assert sorted(bank)==strings
    return bundle(new,bank),bundle(old,raw_bank(R/'31/fresh.npz'))


def backbone(base):
    model,h=restore(base,'decoder')
    assert model.seeds==DEFAULT and model.n==81 and model.m==225
    model.requires_grad_(False).eval()
    return model,h


def code(x):
    return encode(x,AXES,9)


@t.no_grad()
def ordered(net,h,items,lags=(0,)):
    # Flatten in [XY/YX, topic, now/first] order, with the same two candidates.
    n=items.size(0)
    x=code(items)
    k=encode(items[:,:2],AXES,15)
    assert not (k[:,0]==k[:,1]).all(-1).any()
    assert not (x[:,0]==x[:,1]).all(-1).any()
    bank=raw_bank(R/'31/fresh.npz')
    seq=t.cat([x[:,:2],x[:,:2].flip(1)],0)
    cur=h.expand(P,2*n,81)
    def shared(text):
        return code(bank[text]).expand(P,2*n,81)
    for turn in (0,1):
        cur=net.observe(cur,seq[:,turn].expand_as(cur),shared('记下了。'))
    query=x[:,2:].repeat(2,1,1).reshape(1,4*n,81).expand(P,-1,-1)
    candidates=k[None,None,:,None].expand(P,2,n,2,2,225).reshape(P,4*n,2,225)
    labels=t.tensor([[1,0],[0,1]])[:,None,:].expand(2,n,2).reshape(1,-1).expand(P,-1)
    for lag in range(max(lags)+1):
        if lag in lags:
            # No answer from either of these questions goes back into cur.
            z=net.online.current(cur.repeat_interleave(2,1),query)
            prediction=net.predictor(z)
            yield lag, prediction, candidates, labels
        if lag<max(lags):
            a,b=FILL[lag]
            cur=net.observe(cur,shared(a),shared(b))


@t.no_grad()
def train_samples(net,h,d):
    _,a,k,labels=next(ordered(net,h,school()))
    x,y=doubled(code(d.raw[:,:60])).unbind(2)
    _,p,_=rollout(net,x,y)
    early=d.date<60
    ix=d.gold[0,:60].any(-1)
    gold=doubled(d.gold[:,:60,early])[:,ix]
    mask=d.known[:60,early][ix]
    assert ix.sum()==31 and (gold.sum(-1)==1).all() and not (gold & ~mask).any()
    bank=keys(d,15)[early].expand(P,31,-1,-1)
    return (a,k,labels,None),(p[:,ix],bank,gold.long().argmax(-1),mask)


@t.no_grad()
def test_start(net,h,d):
    x,y=doubled(code(d.raw[:,60:80])).unbind(2)
    for j in range(20):
        h=net.observe(h,x[:,j:j+1],y[:,j:j+1])
    ix=d.spans['test']
    query=doubled(code(d.raw[:,ix,0]))
    a=net.predictor(net.online.current(h.expand_as(query),query))
    bank=keys(d,15).expand(P,len(ix),-1,-1)
    gold=doubled(d.gold[:,ix])
    assert gold.sum()==160 and d.known[ix].all()
    return h,a,bank,gold
