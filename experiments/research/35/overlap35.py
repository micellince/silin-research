"""Conditional prediction with a fixed-size precision matrix.

This is an exploratory addition to the sealed protocol in route35. The two
ternary ports, target, codebook and readout are identical. Only credit
assignment at an actual observation differs.
"""
from route35 import Dual, Routing, CONFIG, normalize, tri, t, np, json, Path, asdict, Route
from dataclasses import replace
import os, tempfile

DEFAULT_RIDGE=3/17
VARIANTS={
    'delta_pair':('pair',None),
    'delta_dual':('dual',None),
    'delta_half':('half',None),
    'delta_all':('all_ctx',None),
    'rls_pair':('pair',DEFAULT_RIDGE),
    'rls_dual':('dual',DEFAULT_RIDGE),
    'rls_linear':('linear_ctx',DEFAULT_RIDGE),
    'rls_half':('half',DEFAULT_RIDGE),
    'rls_all':('all_ctx',DEFAULT_RIDGE),
    'fine_dual':('dual',.01),
    'fine_half':('half',.01),
    'fixed_zero':('untrained',None),
}

class Regularized(Dual):
    VERSION='silin35/regularized/1'
    def __init__(self,circuit,batch=1,ridge=DEFAULT_RIDGE):
        super().__init__(circuit,batch)
        if not (0 < ridge <= 10): raise ValueError('Invalid ridge')
        self.ridge=float(ridge)
        self.P=t.eye(self.spec.width).repeat(batch,1,1)

    @t.no_grad()
    def observe(self,x,y,*,learn=True):
        self._check(y)
        if x.shape!=y.shape or y.size(1)!=1:
            raise ValueError('Commit exactly one complete exchange per world')
        prior=self.predict(x)
        r=self.c.content(y)
        m=prior.offset+self.c.gain*self.c.expand(r)
        residual=r-prior.drive
        if learn and self.spec.learn_predictor:
            # P = ridge * (ridge I + sum k^T k)^-1, initialized to I.
            # The gain is smaller along directions already seen many times.
            # The factor is shared across answer coordinates, never people.
            k=normalize(prior.key)
            h=k@self.P
            denom=self.ridge+(k*h).sum(-1,keepdim=True)
            g=h/denom
            self.weights.addcmul_(g.mT,residual)
            self.P.addcmul_(g.mT,h,value=-1.)
        if learn and self.spec.learn_decoder:
            z=normalize(r)
            dz=z@self.decoder
            denom=1+self.spec.read_eta*(dz*z).sum(-1,keepdim=True)
            self.decoder.addcmul_(dz.mT,dz/denom,value=-self.spec.read_eta)
        self.m=m
        self.turn+=1
        return dict(forecast=prior.A,actual=tri(m,self.c.theta),
                    surprise=residual.square().mean(-1))

    def clone(self):
        other=Regularized(self.c,self.batch,self.ridge)
        other.turn=self.turn
        for name in ('m','weights','decoder','P'):
            setattr(other,name,getattr(self,name).clone())
        return other

    def save(self,path):
        if self.batch!=1: raise ValueError('Save one person at a time')
        path=Path(path)
        meta=dict(version=self.VERSION,seed=self.c.seed,turn=self.turn,ridge=self.ridge,
                  spec=asdict(self.spec))
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            temp=Path(f.name)
            try:
                np.savez_compressed(f,meta=json.dumps(meta),m=self.m.numpy(),
                                    weights=self.weights.numpy(),P=self.P.numpy(),
                                    decoder=self.decoder.numpy())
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
            obj=cls(Routing(Route(**meta['spec']),meta['seed']),ridge=meta['ridge'])
            obj.turn=meta['turn']
            for name in ('m','weights','decoder','P'):
                a=z[name]
                if a.shape!=tuple(getattr(obj,name).shape) or a.dtype!=np.float32 or not np.isfinite(a).all():
                    raise ValueError('Invalid tensor: '+name)
                setattr(obj,name,t.from_numpy(a))
            for z in (obj.decoder,obj.P):
                if not t.allclose(z,z.mT,atol=1.e-5,rtol=1e-5) or t.linalg.cholesky_ex(z).info.item():
                    raise ValueError('Invalid inverse moment')
            return obj

def make(tag,seed,batch=1):
    config,ridge=VARIANTS[tag]
    c=Routing(CONFIG[config],seed)
    return Dual(c,batch) if ridge is None else Regularized(c,batch,ridge)
