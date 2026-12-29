"""Silin 35. Fully local, typed, ternary signals and floating internal accumulators.

Batch slots are different worlds. A shared fixed circuit gives them exactly the
same starting point. There is NO cross-world reduction when learning or reading.
The predictor never receives an answer, a question label or a candidate list.
"""
from dataclasses import dataclass, asdict, replace
import math
import os
from pathlib import Path
from typing import NamedTuple
from corpus35 import t, F, np, tri, json, generator


@dataclass(frozen=True)
class Spec:
    width: int = 1024
    block: int = 256
    relay: int = 256
    fan: int = 12
    theta: float = .42
    spread: float = .12
    multi_decay: bool = True
    recurrent: bool = True
    sparse: bool = True
    learn_predictor: bool = True
    learn_decoder: bool = True
    wide: bool = False
    eta: float = .85
    read_eta: float = .35
    floor: float = .32
    gap: float = .08

    def __post_init__(self):
        if not 0 < self.width <= 4096 or self.block<=0 or self.width%self.block:
            raise ValueError('Choose a whole number of positive prediction blocks')
        if not (0 < self.fan < self.width and self.relay > 1):
            raise ValueError('Invalid fan or relay')
        if not 0 <= self.spread < self.theta or not 0 < self.eta <= 1:
            raise ValueError('Invalid threshold or predictor update rate')
        if not 0 <= self.read_eta <= 1 or not 0 <= self.floor <= 1 or not 0 <= self.gap <= 2:
            raise ValueError('Invalid decoder settings')


class Prediction(NamedTuple):
    key: t.Tensor          # -1, 0, 1. Shape [world, probe, neuron].
    offset: t.Tensor       # Known contribution from past + question; never sent.
    drive: t.Tensor        # Forecast of missing contribution from the actual reply.
    latent: t.Tensor       # Internal predicted integrator before ternary threshold.
    A: t.Tensor            # State predicted BEFORE observing the actual reply.


class Output(NamedTuple):
    A: t.Tensor
    B: t.Tensor
    Q: t.Tensor
    scores: t.Tensor
    choice: t.Tensor
    top: t.Tensor
    margin: t.Tensor


def normalize(x):
    return F.normalize(x,dim=-1,eps=1e-8)


def project(raw, spec, seed):
    # Input already contains either 81 ternary signs or 512 frozen centered
    # coordinates. The matrix rows are a common prefix across widths.
    wanted=512 if spec.wide else 81
    if raw.shape[-1]!=wanted:
        raise ValueError('Unexpected encoder width')
    w=t.randn(4096,wanted,generator=generator(seed+33000))[:spec.width]
    return tri(normalize(raw)@w.T)


def select(scores,spec):
    """Read-only decision. A code is never treated as a database identifier."""
    shape=scores.shape[:-1]
    if not scores.size(-1):
        x=scores.new_zeros(shape)
        return t.full(shape,-1,dtype=t.long),x,x
    best,ix=scores.max(-1)
    if scores.size(-1)>1:
        margin=best-scores.topk(2,dim=-1).values[...,1]
    else:
        margin=best.clamp_min(0.)
    accept=(best>=spec.floor)&(margin>=spec.gap)&(margin>1e-6)
    return ix.masked_fill(~accept,-1),best,margin


class Circuit:
    """Immutable wiring. No subject's learned weights or past inputs here."""
    def __init__(self,spec,seed):
        self.spec=spec
        self.seed=int(seed)
        d=spec.width
        rng=np.random.default_rng(self.seed+35507)
        self.theta=spec.theta+spec.spread*t.from_numpy(
            rng.permutation(np.linspace(-1.,1.,d,dtype=np.float32)))
        lam=t.tensor([.20,.50,.80,.94]).repeat(math.ceil(d/4))[:d]
        self.decay=lam[rng.permutation(d)] if spec.multi_decay else t.full((d,),float(lam.mean()))
        self.gain=(1.-self.decay.square()).sqrt()
        self.bias=.055*t.randn(d,generator=generator(self.seed+35061))
        # Indices have no spatial coordinates. All inbound edges are distinct.
        edges=np.stack([rng.choice(d-1,size=spec.fan,replace=False) for _ in range(d)])
        edges+=(edges>=np.arange(d)[:,None])
        self.source=t.from_numpy(edges)
        self.sign=t.from_numpy(rng.choice([-1.,1.],size=edges.shape).astype(np.float32))
        self.map=t.randn(d,spec.relay,generator=generator(self.seed+35100))

    def mix(self,z):
        if not self.spec.sparse:
            return 0.
        return (z[...,self.source]*self.sign).sum(-1)/math.sqrt(self.spec.fan)

    def relay(self,a):
        # Same mapping for every story and output candidate. No corpus lookup.
        return tri(normalize(a)@self.map)

    def content(self,reply):
        # Stand-alone reply code. This formula has no access to the paired
        # question, to the response's position, or to a particular world.
        return self.relay(tri(self.gain*reply,self.theta))


class Network:
    """A complete learnable predictor plus two-stage memory readout.

    Only observe() advances an experience. Passing cold=True tests the learned
    weights from a neutral integrator without resetting the live state.
    """
    VERSION=1

    def __init__(self,circuit,batch=1):
        if batch<=0:
            raise ValueError('Empty batch')
        self.c=circuit
        self.spec=s=circuit.spec
        self.batch=batch
        self.turn=0
        self.m=t.zeros(batch,1,s.width)
        self.weights=t.zeros(batch,s.width//s.block,s.block,s.block)
        self.decoder=t.eye(s.relay).repeat(batch,1,1)

    def _check(self,x):
        if x.ndim!=3 or x.size(0)!=self.batch or x.size(2)!=self.spec.width or x.size(1)==0:
            raise ValueError('Expected [world, probe, neuron]')
        if x.dtype!=t.float32 or not ((x==0)|(x==1)|(x==-1)).all():
            raise ValueError('The input interface accepts only ternary symbols')

    def _units(self,k):
        return normalize(k.unflatten(-1,(-1,self.spec.block)).transpose(1,2))

    @t.no_grad()
    def predict(self,x,*,cold=False):
        self._check(x)
        c=self.c
        m=t.zeros_like(self.m) if cold or not self.spec.recurrent else self.m
        prev=tri(m,c.theta)
        linked=c.mix(prev)
        key=tri(.85*x+.22*c.mix(x)+.20*prev+.13*linked+c.bias,c.theta)
        offset=c.decay*m+c.gain*(.17*key+.14*linked+c.bias)
        drive=(self._units(key)@self.weights).transpose(1,2).flatten(-2)
        latent=offset+c.gain*drive
        return Prediction(key,offset,drive,latent,tri(latent,c.theta))

    @t.no_grad()
    def decode(self,a,contents):
        # This is the only stage that reads external candidates. The two
        # transformations can be inspected or ablated independently.
        b=self.c.relay(a)
        q=tri(normalize(t.bmm(normalize(b),self.decoder))*math.sqrt(self.spec.relay))
        scores=normalize(q)@normalize(contents).T
        return Output(a,b,q,scores,*select(scores,self.spec))

    def ask(self,x,contents,*,cold=False):
        return self.decode(self.predict(x,cold=cold).A,contents)

    @t.no_grad()
    def observe(self,x,y,*,learn=True):
        self._check(y)
        if x.shape!=y.shape or y.size(1)!=1:
            raise ValueError('Commit exactly one complete question/answer per world')
        # The forecast is formed before using the answer. The true next state
        # is independent of the forecast; errors cannot write imagined history.
        prior=self.predict(x)
        actual=prior.offset+self.c.gain*y
        # (actual - latent)/gain equals y - drive. Use the equivalent form
        # without division, irrespective of fast or slow integration time.
        error=y-prior.drive
        if learn and self.spec.learn_predictor:
            k=self._units(prior.key)
            delta=error.unflatten(-1,(-1,self.spec.block)).transpose(1,2)
            self.weights.addcmul_(k.transpose(-1,-2),delta,value=self.spec.eta)
        if learn and self.spec.learn_decoder:
            # One normalized delta-rule step maps an observed snapshot toward
            # the content-only representation of its own realized reply.
            b=normalize(self.c.relay(tri(actual,self.c.theta)))
            target=normalize(self.c.content(y))
            residual=target-t.bmm(b,self.decoder)
            self.decoder.addcmul_(b.mT,residual,value=self.spec.read_eta)
        self.m=actual
        self.turn+=1
        return dict(forecast=prior.A,actual=tri(actual,self.c.theta),
                    surprise=error.square().mean(-1))

    def clone(self):
        other=Network(self.c,self.batch)
        other.turn=self.turn
        other.m=self.m.clone()
        other.weights=self.weights.clone()
        other.decoder=self.decoder.clone()
        return other

    def save(self,path):
        # Per-person learned state only. The content archive is separate.
        if self.batch!=1:
            raise ValueError('Save a single individual at a time')
        path=Path(path)
        tmp=path.with_suffix(path.suffix+'.writing')
        meta=dict(version=self.VERSION,seed=self.c.seed,turn=self.turn,spec=asdict(self.spec))
        with tmp.open('xb') as f:
            np.savez_compressed(f,meta=json.dumps(meta),m=self.m.numpy(),
                                weights=self.weights.numpy(),decoder=self.decoder.numpy())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(z['meta'].item())
            if meta['version']!=cls.VERSION or type(meta['turn']) is not int or meta['turn']<0:
                raise ValueError('Incompatible snapshot')
            out=cls(Circuit(Spec(**meta['spec']),meta['seed']))
            out.turn=meta['turn']
            for name in ['m','weights','decoder']:
                a=z[name]
                if a.shape!=tuple(getattr(out,name).shape) or a.dtype!=np.float32 or not np.isfinite(a).all():
                    raise ValueError(f'Invalid {name}')
                setattr(out,name,t.from_numpy(a))
            return out
