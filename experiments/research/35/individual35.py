"""Live, single-individual reference implementation for Silin 35.

Input: ternary vectors from the shared frozen text adapter, one row per event.
No corpus, candidate ID, task tag, or external model is read inside the loop.
The three exposed signals are ternary. The in-process sums are float32.
"""
import math
from typing import NamedTuple
from pathlib import Path
import os,json,tempfile
from corpus35 import t,np,tri
from network35 import normalize,select
from overlap35 import make


# The sealed prototype in deviation35.py includes experiment-only imports.
# Keep its streaming update here so loading a person needs no corpus or scorer.
# The joint experiment checks this path against the original frozen probes.
class DifferenceHead:
    """One-person running means and cross-deviation, without an event list."""
    def __init__(self):
        self.n=0
        self.mu=t.zeros(1,1,1024)
        self.center=t.zeros(1,1,256)
        self.cov=t.zeros(1,1024,256)

    def observe(self,k,v):
        # 第一项减去旧均值，第二项减去新均值。这样无需保存过去每一轮，
        # 就能得到与整段事后减均值再相乘相同的交叉离差（浮点误差除外）。
        self.n+=1
        left=k-self.mu
        self.mu.add_(left/self.n)
        self.center.add_((v-self.center)/self.n)
        self.cov.addcmul_(left.mT,v-self.center)

    def predict(self,k):
        return (k-self.mu)@self.cov

    def clone(self):
        other=DifferenceHead()
        other.n=self.n
        for name in ('mu','center','cov'):
            setattr(other,name,getattr(self,name).clone())
        return other

def quant(x):
    return tri(normalize(x)*math.sqrt(x.shape[-1]))

class Snapshot(NamedTuple):
    whole:t.Tensor      # A, next integrated state if the forecast is borne out
    contribution:t.Tensor # B, predicted content of the forthcoming observation
    displacement:t.Tensor # C, shift from the individual's habitual response

class Match(NamedTuple):
    scores:t.Tensor
    choice:t.Tensor     # proposed position or -1; no execution authority
    top:t.Tensor
    margin:t.Tensor

class Individual:
    """An optional candidate catalog is stored *outside* this learned state."""
    VERSION='silin35/person/v1'
    PROFILE='rls_linear+ctx'
    def __init__(self,seed=19):
        if type(seed) is not int or not 0<=seed<2**31:
            raise ValueError('Seed must be a nonnegative 31-bit integer')
        self.seed=seed
        self.net=make('rls_linear',seed)
        self.relative=DifferenceHead()
    @property
    def turn(self):
        return self.net.turn

    def _prepare(self,x,one=False):
        if not isinstance(x,t.Tensor) or x.ndim not in (1,2) or x.device.type!='cpu':
            raise ValueError('Expected CPU trit vector(s)')
        a=x.view(1,1,-1) if x.ndim==1 else x.unsqueeze(0)
        if one and a.shape[1]!=1: raise ValueError('One real event at a time')
        self.net._check(a)
        return a

    @t.no_grad()
    def forecast(self,question):
        """One or many hypothetical queries, all starting from the SAME moment."""
        # 三路共享这次预测。A 含已知历史，B 只带预测的新贡献，C 只测
        # 相对这个个体平时的偏移。三者都没有外部候选列表或答案编号。
        p=self.net.predict(self._prepare(question))
        effect=self.relative.predict(normalize(p.key))
        return Snapshot(p.A[0],self.net.c.code(p.drive)[0],quant(effect)[0])

    @t.no_grad()
    def commit(self,question,observed_reply):
        """Advance only after receiving a real answer. Never feed a proposal back."""
        q=self._prepare(question,True)
        y=self._prepare(observed_reply,True)
        # Same key as predict(). Compute before the transition, in the old state.
        key=self.net.c.bind(q,tri(self.net.m,self.net.c.theta))
        v=self.net.c.content(y)
        out=self.net.observe(q,y)
        self.relative.observe(normalize(key),v)
        assert self.relative.n==self.turn
        return out

    @t.no_grad()
    def reply_codes(self,replies):
        """For building a separate content bank. No question or time is used."""
        return self.net.c.content(self._prepare(replies)[0])

    @t.no_grad()
    def match(self,contribution,catalog):
        """An optional Memory decoder. Only B and the caller's catalog are needed."""
        for arr in (contribution,catalog):
            if (not isinstance(arr,t.Tensor) or arr.device.type!='cpu' or arr.ndim!=2
                    or arr.size(1)!=256 or arr.dtype!=t.float32
                    or not ((arr==1)|(arr==0)|(arr==-1)).all()):
                raise ValueError('Expected a matrix of 256 ternary coordinates')
        b=contribution[None]
        v=b@self.net.decoder
        y=catalog[None]@self.net.decoder
        lengths=((v*b).sum(-1,keepdim=True).clamp_min(1e-12).sqrt()
                *(y*catalog).sum(-1).clamp_min(1e-12).sqrt().unsqueeze(1))
        scores=((v@catalog.T)/lengths)[0]
        return Match(scores,*select(scores,self.net.spec))

    def _state(self):
        return dict(m=self.net.m,weights=self.net.weights,decoder=self.net.decoder,
                    P=self.net.P,mu=self.relative.mu,center=self.relative.center,
                    cov=self.relative.cov)
    def clone(self):
        other=object.__new__(Individual)
        other.seed=self.seed
        other.net=self.net.clone()
        other.relative=self.relative.clone()
        return other

    def save(self,filename):
        """Atomic snapshot of one person. The archive and text encoder stay separate."""
        path=Path(filename)
        meta=dict(version=self.VERSION,profile=self.PROFILE,turn=self.turn,seed=self.seed)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            tmp=Path(f.name)
            try:
                np.savez_compressed(f,meta=json.dumps(meta),
                                    **{k:v.numpy() for k,v in self._state().items()})
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(tmp,path)
            finally:
                tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(z['meta'].item())
            if (meta.get('version')!=cls.VERSION or meta.get('profile')!=cls.PROFILE
                or type(meta.get('turn')) is not int or meta['turn']<0):
                raise ValueError('Incompatible personal snapshot')
            o=cls(meta['seed'])
            if set(z.files)!={'meta',*o._state()}: raise ValueError('Unexpected state fields')
            for name,dest in o._state().items():
                a=z[name]
                if a.dtype!=np.float32 or a.shape!=tuple(dest.shape) or not np.isfinite(a).all():
                    raise ValueError('Invalid state tensor '+name)
                dest.copy_(t.from_numpy(a))
            for matrix in (o.net.P,o.net.decoder):
                if not t.allclose(matrix,matrix.mT,atol=1.e-5,rtol=1.e-5):
                    raise ValueError('Non-symmetric matrix')
                if t.linalg.cholesky_ex(matrix).info.item()!=0:
                    raise ValueError('Invalid inverse moment')
            o.net.turn=o.relative.n=meta['turn']
            return o
