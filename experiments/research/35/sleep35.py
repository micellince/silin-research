"""Optional offline construction of local references, entirely on one person's log."""
from pathlib import Path
import hashlib,json,tempfile,os
from individual35 import Individual, Snapshot, quant
from network35 import normalize,tri
from corpus35 import t,np

def fingerprint(person):
    h=hashlib.sha256()
    h.update(json.dumps([person.VERSION,person.PROFILE,person.seed,person.turn]).encode())
    for name,v in person._state().items():
        h.update(name.encode())
        h.update(memoryview(v.contiguous().numpy()).cast('B'))
    return h.hexdigest()

def center(x):
    return x-x.mean(0,keepdim=True)

@t.no_grad()
def replay(person,observations):
    """Reconstruct per-event input keys and response codes only while asleep."""
    if len(observations)!=person.turn or not person.turn:
        raise ValueError('A complete observed trajectory is required')
    m=t.zeros_like(person.net.m)
    c=person.net.c
    keys=[]
    content=[]
    for q,y in observations:
        prev=tri(m,c.theta)
        x=person._prepare(q,True)
        k=normalize(c.bind(x,prev))
        r=c.content(person._prepare(y,True))
        offset=c.decay*m+c.gain*(.32*x+.14*c.mix(prev)+c.bias)
        m=offset+c.gain*c.expand(r)
        keys.append(k[0,0])
        content.append(r[0,0])
    k,r=t.stack(keys),t.stack(content)
    # Reject incomplete/stale histories. These checks are for consistency,
    # not an authenticated ledger. Neural state never substitutes for a log.
    if not (t.equal(m,person.net.m)
            and t.allclose(k.mean(0),person.relative.mu[0,0],rtol=0,atol=2e-6)
            and t.allclose(r.mean(0),person.relative.center[0,0],rtol=0,atol=2e-6)
            and t.allclose(center(k).T@center(r),person.relative.cov[0],rtol=2e-5,atol=2e-5)):
        raise ValueError('History disagrees with this subject')
    return k,r

class LocalReference:
    """A disposable, per-checkpoint sidecar. Only a pair of centered maps is retained."""
    VERSION='35/local/1'
    def __init__(self,person,axis,means,scatter,counts,ratio):
        self.person=person
        self.revision=person.turn
        self.axis=axis
        self.means=means
        self.scatter=scatter
        self.counts=counts
        self.ratio=ratio

    @property
    def active(self):
        return bool(self.counts) and self.person.turn==self.revision

    @classmethod
    @t.no_grad()
    def build(cls,person,events):
        return cls._fit(person,*replay(person,events))[0]

    @classmethod
    @t.no_grad()
    def _fit(cls,person,k,r):
        """One decomposition for both a frozen checkpoint and continued use.

        Normal callers go through replay() to verify the trajectory. The
        laboratory can also supply real keys captured at each commit.
        """
        # The two signs are coupled through S @ right. Flipping the sign of
        # either singular vector cannot change the received answers.
        s=person.relative.cov[0].double()
        values,vectors=t.linalg.eigh(s.T@s)
        largest,second=values[-2:].flip(0).clamp_min(0).sqrt()
        ratio=float(largest/second.clamp_min(1.e-12))
        right=vectors[:,-1]
        left=(s@right/largest.clamp_min(1.e-12)).float()
        origin=r.double().mean(0)
        groups=((r.double()-origin)@right)>0
        sizes=[int((groups==i).sum()) for i in (0,1)]
        if ratio<2. or min(sizes)<4:
            return cls(person,t.zeros(1024),t.empty(0,1024),t.empty(0,1024,256),[],ratio),None
        means=[]
        local=[]
        targets=[]
        for i in range(2):
            chosen=(groups==i)
            means.append(k[chosen].mean(0))
            local.append(center(k[chosen]).T@center(r[chosen]))
            targets.append(r[chosen].mean(0))
        side=cls(person,left,t.stack(means),t.stack(local),sizes,ratio)
        return side,(right,origin,t.stack(targets))

    def project(self,key):
        if not self.active:
            return self.person.relative.predict(key[None])[0],t.full((len(key),),-1)
        # No original reply or candidate is accessible at inference.
        group=((key-self.person.relative.mu[0,0])@self.axis>0).long()
        p=t.empty(len(key),256)
        for i in range(2):
            take=(group==i)
            p[take]=(key[take]-self.means[i])@self.scatter[i]
        return p,group

    @t.no_grad()
    def forecast(self,x):
        person=self.person
        if not self.active: return person.forecast(x)
        prior=person.net.predict(person._prepare(x))
        v,_=self.project(normalize(prior.key)[0])
        return Snapshot(prior.A[0],person.net.c.code(prior.drive)[0],quant(v))

    def save(self,path):
        if self.revision!=self.person.turn: raise ValueError('Stale local reference')
        path=Path(path)
        meta=dict(version=self.VERSION,person=fingerprint(self.person),
                  counts=self.counts,ratio=self.ratio)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            tmp=Path(f.name)
            try:
                np.savez_compressed(f,meta=json.dumps(meta),axis=self.axis.numpy(),
                                    means=self.means.numpy(),scatter=self.scatter.numpy())
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(tmp,path)
            finally: tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls,path,person):
        with np.load(path,allow_pickle=False) as z:
            m=json.loads(z['meta'].item())
            if m['version']!=cls.VERSION or m['person']!=fingerprint(person):
                raise ValueError('Local reference belongs to a different state')
            sizes=m['counts']
            if (len(sizes) not in (0,2) or any(type(i)!=int or i<4 for i in sizes)
                or (sizes and sum(sizes)!=person.turn) or not np.isfinite(m['ratio'])):
                raise ValueError('Invalid local reference metadata')
            a=[z[k] for k in ('axis','means','scatter')]
            dims=[(1024,),(len(sizes),1024),(len(sizes),1024,256)]
            if any(x.shape!=d or x.dtype!=np.float32 or not np.isfinite(x).all()
                   for x,d in zip(a,dims)):
                raise ValueError('Invalid local reference tensors')
            return cls(person,*(t.from_numpy(x) for x in a),sizes,m['ratio'])
