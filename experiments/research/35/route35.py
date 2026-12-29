"""A predictor with two ternary ports. Never sees candidate IDs or event IDs.

A is a full impending state. B communicates only the predicted contribution
of this event. The readout (a learned metric) stays local to the individual.
A true answer can change the person. Asking the same question cannot.
"""
from dataclasses import dataclass, asdict, replace
from typing import NamedTuple
from pathlib import Path
import math, os, json, tempfile
from corpus35 import np, t, tri
from network35 import Network, Circuit, Spec, Prediction, select, normalize

@dataclass(frozen=True)
class Route(Spec):
    wide: bool = True
    context: int = 256
    paired: bool = True
    relative: bool = True
    read_eta: float = .70
    def __post_init__(self):
        super().__post_init__()
        if type(self.context) is not int or not 0 <= self.context <= self.width:
            raise ValueError('Invalid number of context coordinates')
        if self.width != 1024 or self.relay != 256:
            raise ValueError('This family fixes the synapse budget at 1024 x 256')

STANDARD=Route()
CONFIG={
    'dual': STANDARD,
    'plain': replace(STANDARD,context=0,paired=False),
    'pair': replace(STANDARD,context=0),
    'linear_ctx': replace(STANDARD,paired=False),
    'half': replace(STANDARD,context=512),
    'all_ctx': replace(STANDARD,context=1024),
    'narrow': replace(STANDARD,wide=False),
    'fixed': replace(STANDARD,learn_decoder=False),
    'absolute': replace(STANDARD,relative=False),
    'untrained': replace(STANDARD,learn_predictor=False,learn_decoder=False),
}

class Result(NamedTuple):
    A: t.Tensor
    B: t.Tensor
    scores: t.Tensor
    choice: t.Tensor
    top: t.Tensor
    margin: t.Tensor
    strength: t.Tensor

class Routing(Circuit):
    def __init__(self,spec,seed):
        super().__init__(spec,seed)
        cycle=np.random.default_rng(35481+seed).permutation(spec.width)
        mate=np.empty_like(cycle)
        mate[cycle]=np.roll(cycle,1)
        self.mate=t.from_numpy(mate)
        self.context_source=t.from_numpy(
            np.random.default_rng(35513+seed).permutation(spec.width))

    def bind(self,x,prev):
        split=self.spec.width-self.spec.context
        identity=x[...,:split]
        if self.spec.paired:
            identity=identity*x[...,self.mate[:split]]
        # The two pools share an error, but only one needs the preceding state.
        # No context cell can fire if the previous state is empty.
        context=x[...,split:]*prev[...,self.context_source[split:]]
        return t.cat((identity,context),-1)

    def code(self,p):
        # Performance at low energy must be checked on unanswerable probes.
        if self.spec.relative:
            p=normalize(p)*math.sqrt(self.spec.relay)
        return tri(p)

    def expand(self,b):
        # Transpose of the fixed projection. This is not an inverse.
        return tri(normalize(b)@self.map.T,self.theta)

class Dual(Network):
    VERSION='silin35/ports/1'
    def __init__(self,circuit,batch=1):
        if type(batch) is not int or batch<1: raise ValueError('Invalid batch')
        self.c=circuit
        self.spec=s=circuit.spec
        self.batch=batch
        self.turn=0
        self.m=t.zeros(batch,1,s.width)
        self.weights=t.zeros(batch,s.width,s.relay)
        # Positive definite inverse second moment of reply directions.
        self.decoder=t.eye(s.relay).repeat(batch,1,1)

    @t.no_grad()
    def predict(self,x,*,cold=False):
        self._check(x)
        c=self.c
        m=t.zeros_like(self.m) if cold or not self.spec.recurrent else self.m
        prev=tri(m,c.theta)
        key=c.bind(x,prev)
        p=normalize(key)@self.weights
        offset=c.decay*m+c.gain*(.32*x+.14*c.mix(prev)+c.bias)
        latent=offset+c.gain*c.expand(c.code(p))
        return Prediction(key,offset,p,latent,tri(latent,c.theta))

    @t.no_grad()
    def decode(self,prior,contents):
        if contents.ndim!=2 or contents.size(1)!=self.spec.relay or contents.dtype!=t.float32:
            raise ValueError('Expected a list of 256-cell reply codes')
        if not ((contents==0)|(contents==1)|(contents==-1)).all():
            raise ValueError('Candidate codes must be ternary')
        b=self.c.code(prior.drive)
        v=b@self.decoder
        y=contents.unsqueeze(0)@self.decoder
        denom=((v*b).sum(-1,keepdim=True).clamp_min(1e-12).sqrt()
               *(y*contents).sum(-1).clamp_min(1e-12).sqrt().unsqueeze(1))
        scores=(v@contents.T)/denom
        strength=prior.drive.square().mean(-1).sqrt()
        return Result(prior.A,b,scores,*select(scores,self.spec),strength)

    def ask(self,x,contents,*,cold=False):
        return self.decode(self.predict(x,cold=cold),contents)

    @t.no_grad()
    def observe(self,x,y,*,learn=True):
        self._check(y)
        if x.shape!=y.shape or y.size(1)!=1:
            raise ValueError('Commit exactly one complete exchange per world')
        prior=self.predict(x)
        # The actual transition cannot depend on the forecast or on the
        # candidate index. A prediction error only changes later predictions.
        r=self.c.content(y)
        m=prior.offset+self.c.gain*self.c.expand(r)
        residual=r-prior.drive
        if learn and self.spec.learn_predictor:
            self.weights.addcmul_(normalize(prior.key).mT,residual,value=self.spec.eta)
        if learn and self.spec.learn_decoder:
            # D <- (I + alpha sum r^T r)^(-1), r normalized per experience.
            # This is not a second supervised classifier and needs no replay.
            z=normalize(r)
            dz=z@self.decoder
            denom=1+self.spec.read_eta*(dz*z).sum(-1,keepdim=True)
            self.decoder.addcmul_(dz.mT,dz/denom,value=-self.spec.read_eta)
        self.m=m
        self.turn+=1
        return dict(forecast=prior.A,actual=tri(m,self.c.theta),
                    surprise=residual.square().mean(-1))

    def clone(self):
        other=Dual(self.c,self.batch)
        other.spec=self.spec
        other.turn=self.turn
        for k in ('m','weights','decoder'):
            setattr(other,k,getattr(self,k).clone())
        return other

    def save(self,path):
        if self.batch!=1: raise ValueError('Save one person at a time')
        path=Path(path)
        meta=dict(version=self.VERSION,seed=self.c.seed,turn=self.turn,spec=asdict(self.spec))
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            temp=Path(f.name)
            try:
                np.savez_compressed(f,meta=json.dumps(meta),m=self.m.numpy(),
                                    weights=self.weights.numpy(),decoder=self.decoder.numpy())
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(temp,path)
            finally:
                temp.unlink(missing_ok=True)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(z['meta'].item())
            if meta['version']!=cls.VERSION or type(meta['turn']) is not int or meta['turn']<0:
                raise ValueError('Invalid state format')
            obj=cls(Routing(Route(**meta['spec']),meta['seed']))
            obj.turn=meta['turn']
            for name in ('m','weights','decoder'):
                a=z[name]
                if a.shape!=tuple(getattr(obj,name).shape) or a.dtype!=np.float32 or not np.isfinite(a).all():
                    raise ValueError('Invalid tensor: '+name)
                setattr(obj,name,t.from_numpy(a))
            if not t.allclose(obj.decoder,obj.decoder.mT,atol=2e-6,rtol=1e-5):
                raise ValueError('Invalid metric')
            if t.linalg.cholesky_ex(obj.decoder).info.item()!=0:
                raise ValueError('Degenerate metric')
            return obj

def build(tag,seed,batch=1):
    return Dual(Routing(CONFIG[tag],seed),batch)
