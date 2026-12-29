"""One living numerical state across commits and selective offline updates.

The optional local readout keeps its split axes fixed until the next sleep.
An external timeline is needed to re-learn that split, never for a preview.
"""
from pathlib import Path
import json,os,tempfile
from individual35 import Individual,Snapshot,quant
from sleep35 import LocalReference,replay
from network35 import normalize,tri
from corpus35 import t,np

class Continuing:
    VERSION='silin35/continue/v1'
    def __init__(self,seed=19):
        self.person=Individual(seed)
        self._clear()
    def _clear(self):
        self.readouts={}
        self.prepared=0

    @property
    def turn(self): return self.person.turn
    @property
    def active(self): return bool(self.readouts)

    @t.no_grad()
    def sleep(self,events):
        """Fit a new pair of subject-specific routes from verified observations."""
        p=self.person
        reference,aux=LocalReference._fit(p,*replay(p,events))
        if not reference.active:
            self._clear()
            return False
        # The codebook and activation boundary are frozen between sleep phases.
        right,r0,targets=aux
        n=t.tensor(reference.counts,dtype=t.long)
        h=dict(left=reference.axis,right=right,origin_r=r0,origin_k=p.relative.mu[0,0].clone(),
               counts=n,means=reference.means,scatter=reference.scatter,
               targets=targets)
        self.readouts=h
        self.prepared=p.turn
        return True

    @t.no_grad()
    def forecast(self,x):
        if not self.active: return self.person.forecast(x)
        p=self.person
        z=p.net.predict(p._prepare(x))
        k=normalize(z.key)[0]
        h=self.readouts
        ids=(((k-h['origin_k'])@h['left'])>0).long()
        u=t.empty(len(k),256)
        for i in (0,1):
            sel=ids==i
            if sel.any(): u[sel]=(k[sel]-h['means'][i])@h['scatter'][i]
        return Snapshot(z.A[0],p.net.c.code(z.drive)[0],quant(u))

    @t.no_grad()
    def commit(self,q,y):
        p=self.person
        if not self.active: return p.commit(q,y)
        # Only the realized y may select the group into which this event writes.
        h=self.readouts
        c=p.net.c
        x=p._prepare(q,True)
        v=c.content(p._prepare(y,True))[0,0]
        k=normalize(c.bind(x,tri(p.net.m,c.theta)))[0,0]
        group=int(((v.double()-h['origin_r'])@h['right'])>0)
        stats=p.commit(q,y)
        i=group
        h['counts'][i]+=1
        n=int(h['counts'][i])
        left=k-h['means'][i]
        h['means'][i].add_(left/n)
        h['targets'][i].add_((v-h['targets'][i])/n)
        h['scatter'][i].addcmul_(left[:,None],(v-h['targets'][i])[None,:])
        return stats

    def save(self,filename):
        """One atomic, non-pickle file. The external message archive is excluded."""
        path=Path(filename)
        meta=dict(version=self.VERSION,profile=self.person.PROFILE,turn=self.turn,
                  seed=self.person.seed,prepared=self.prepared)
        state={**self.person._state(),**self.readouts}
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            temp=Path(f.name)
            try:
                np.savez_compressed(f,meta=json.dumps(meta),**{k:v.numpy() for k,v in state.items()})
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(temp,path)
            finally: temp.unlink(missing_ok=True)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(z['meta'].item())
            turn,step=meta['turn'],meta['prepared']
            if (meta['version']!=cls.VERSION or meta['profile']!=Individual.PROFILE
                or type(turn) is not int or type(step) is not int or not 0<=step<=turn):
                raise ValueError('Invalid revision or profile')
            obj=cls(meta['seed'])
            if step:
                obj.readouts={
                    'left':t.empty(1024),'right':t.empty(256,dtype=t.float64),
                    'origin_r':t.empty(256,dtype=t.float64),'origin_k':t.empty(1024),
                    'counts':t.empty(2,dtype=t.int64),'means':t.empty(2,1024),
                    'scatter':t.empty(2,1024,256),'targets':t.empty(2,256)}
            state={**obj.person._state(),**obj.readouts}
            if set(z.files)!={'meta',*state}: raise ValueError('Invalid checkpoint fields')
            for k,v in state.items():
                a=z[k]
                if (a.shape!=tuple(v.shape) or a.dtype!=v.numpy().dtype or not np.isfinite(a).all()):
                    raise ValueError('Invalid state tensor '+k)
                v.copy_(t.from_numpy(a))
            if step:
                counts=obj.readouts['counts'].tolist()
                if sum(counts)!=turn or min(counts)<4: raise ValueError('Invalid local counts')
                for k in ('left','right'):
                    if abs(float(obj.readouts[k].norm())-1)>1.e-4: raise ValueError('Invalid axis')
            for m in (obj.person.net.P,obj.person.net.decoder):
                if not t.allclose(m,m.mT,atol=1.e-5,rtol=1e-5) or t.linalg.cholesky_ex(m).info.item():
                    raise ValueError('Invalid inverse moment matrix')
            obj.person.net.turn=obj.person.relative.n=turn
            obj.prepared=step
            return obj
