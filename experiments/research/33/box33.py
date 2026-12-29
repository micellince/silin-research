"""Variable-width JEPA-style predictor only. No decoder, label or identity input."""
from pathlib import Path
from copy import deepcopy
import sys, os, time
ROOT=Path(__file__).resolve().parent
R=ROOT.parent
sys.path.insert(0,str(R/'30'))
from model import (t, F, nn, SEEDS, unit, symbol, tri, objective, gradient_step,
                   StateEncoder, Predictor, Silin, K, DECAY)
from lab import np,json,digest
SIZES=(2,4,6,9,16,32,64)
PEOPLE=tuple(i for i in SEEDS for _ in range(2))
BATCH=len(PEOPLE)
OUT=ROOT/'results'


def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def fixed(seeds,offset,width,n):
    # Sample a maximum-size array, then take the same prefix for every size.
    # Only a local generator is used. Both people share the same initial values.
    z=t.stack([t.randn(64**2,width,generator=t.Generator().manual_seed(s+offset))[:n].clone()
               for s in seeds])
    return z.repeat_interleave(2,0)


def indices(n):
    grid=t.arange(1,n*n+1,dtype=t.float).reshape(1,1,n,n)
    return F.unfold(grid,K,padding=K//2)[0].T.long().contiguous()


class Grid(nn.Module):
    def __init__(self,side,offset):
        super().__init__()
        self.register_buffer('idx',indices(side))
        fan=(self.idx!=0).sum(1).float()[:,None]
        w=fixed(SEEDS,offset,K*K,side**2)
        # Same initial variance as an interior cell with 25 live inputs.
        self.w=nn.Parameter(.022*w*(K/fan.sqrt())*(self.idx!=0))

    def forward(self,x):
        return (F.pad(x,(1,0))[:,:,self.idx]*self.w[:,None]).sum(-1)


class Online(StateEncoder):
    def __init__(self,side):
        nn.Module.__init__(self)
        self.side=side
        self.sense=Grid(side,101)
        self.history=Grid(side,102)
        self.assimilate=Grid(side,103)
        self.gates=nn.Parameter(.012*fixed(SEEDS,104,2,side**2))
        self.bias=nn.Parameter(t.zeros(BATCH,1,2))

    def gain(self,x):
        return t.tanh(t.bmm(x,self.gates)*(9/self.side)+self.bias)

    def current(self,h,x):
        g=self.gain(x)
        a=(.81+g[:,:,:1])*x+(.31+1.45*g[:,:,1:])*h
        return symbol(a+self.sense(x)+self.history(h))


class Forecast(Predictor):
    def __init__(self,side):
        nn.Module.__init__(self)
        self.a=Grid(side,201)
        self.b=Grid(side,202)


class Box(nn.Module):
    # Retain the old transition and EMA rule, avoiding any quadratic decoder.
    observe=Silin.observe
    target=Silin.target
    update_teacher=Silin.update_teacher

    def __init__(self,side):
        super().__init__()
        self.side=side
        self.online=Online(side)
        self.predictor=Forecast(side)
        self.teacher=deepcopy(self.online).requires_grad_(False)

    def blank(self):
        return t.zeros(BATCH,1,self.side**2)

    def predict(self,h,x):
        return self.predictor(self.online.current(h,x))


def data():
    # Only cached encoder vectors are used. No raw text inference or downloads.
    from corpus import build
    import hashlib
    people=build()
    txt=[[[row['user'],row['reply']] for row in people[p]] for p in 'AB']
    with np.load(R/'28/results/encoded.npz') as z:
        assert z['token'].item()==hashlib.sha256(json.dumps(txt,ensure_ascii=False).encode()).hexdigest()
        history=t.from_numpy(z['emb'][:,:80].copy())
    def series(folder,name,cache):
        items=json.loads((R/folder/name).read_text())
        with np.load(R/folder/cache) as z:
            lut=dict(zip(z['texts'].tolist(),t.from_numpy(z['raw'])))
        rows=[[*e['choices'],e['now'],e['first']] for e in items]
        assert len(rows)==32
        return t.stack([t.stack([lut[v] for v in row]) for row in rows]),lut,set(sum(rows,[]))
    ref,lut,texts=series('31','new31.json','fresh.npz')
    live,_,new=series('32','holdout.json','unseen.npz')
    assert not texts.intersection(new)
    from probes import FILL
    filler=t.stack([t.stack([lut[v] for v in pair]) for pair in FILL])
    raw=[history,ref,live,lut['记下了。'][None],filler]
    # Exact 32 input code before changing the width. Old PCA is training-only.
    axes=t.load(R/'30/results/projection.pt',map_location='cpu',weights_only=True)
    ext=t.randn(512,45,generator=t.Generator().manual_seed(31009))
    def code81(x):
        c=x-axes['center']
        return t.cat((tri(6*unit(c@axes['basis'])),tri(unit(c)@ext)),-1)
    return [code81(x) for x in raw]


def inputs(side,values):
    # Random, fixed width adapter. Read all 81 symbols, never the original text.
    w=fixed(SEEDS,33000,81,side**2)
    history,*rest=values
    def project(x):
        s=x.shape
        return tri(t.bmm(unit(x.reshape(BATCH,-1,81)),w.mT)).reshape(*s[:-1],side*side)
    return [project(history.repeat(len(SEEDS),1,1,1))]+[project(x.expand(BATCH,*x.shape)) for x in rest]


def fit(net,history):
    # Sequentially bounded training. No future observations in a prediction.
    rates=[dict(params=net.predictor.parameters(),lr=.006),
           dict(params=[v for k,v in net.online.named_parameters() if k!='gates'],lr=.004),
           dict(params=[net.online.gates],lr=.004*9/net.side)]
    opt=t.optim.Adam(rates)
    logs=[]
    for epoch in range(3):
        h=net.blank()
        series=[]
        for start in range(0,60,6):
            pred=[]; goal=[]
            for j in range(start,start+6):
                x,y=history[:,j:j+1].unbind(2)
                z=net.online.current(h,x)
                pred.append(net.predictor(z))
                goal.append(net.target(h,x,y))
                h=net.online.observed(z,y)
            h=h.detach()
            loss=objective(t.cat(pred,1),t.cat(goal,1))
            series.append(loss.detach())
            gradient_step(net,opt,loss)
        logs.append(t.stack(series).mean(0).tolist())
    return logs


@t.no_grad()
def read_history(net,history):
    h=net.blank()
    for j in range(history.shape[1]):
        h=net.observe(h,*history[:,j:j+1].unbind(2))
    return h


@t.no_grad()
def probes(net,h,items,ack,filler,delayed=False,chunk=8):
    # Each topic creates two independent order branches with two independent probes.
    # Reuse neither the outcome nor label of one probe for another.
    def ask(cur,q):
        return net.predict(cur.repeat_interleave(2,1),q)
    immediate=[]; lagged=[]
    for row in items.split(chunk,1):
        seq=t.cat((row[:,:,:2],row[:,:,:2].flip(2)),1)
        q=row[:,:,2:].flatten(1,2).repeat(1,2,1)
        last=h.expand(-1,seq.size(1),-1)
        for j in (0,1):
            last=net.observe(last,seq[:,:,j],ack.expand_as(last))
        immediate.append(ask(last,q).unflatten(1,(2,-1)))
        if delayed:
            for j in range(8):
                u,v=filler[:,j:j+1].unbind(2)
                last=net.observe(last,u.expand_as(last),v.expand_as(last))
            lagged.append(ask(last,q).unflatten(1,(2,-1)))
    def pack(rows):
        z=t.cat(rows,2).flatten(1,2)
        assert (z.abs()<=1).all() and t.equal(z,z.round())
        return z.to(t.int8).numpy()
    return pack(immediate),pack(lagged) if delayed else None
