"""A compact unsupervised displacement readout, compared on two kinds of cues.

The Welford accumulator stores only subject-specific means and cross-scatter.
No class label, test twin, comparison prompt, or task ID enters observe/read.
"""
from inclination35 import (np,t,json,sys,R,ROOT,SEEDS,OUT,FOLDER,data,make,
                           vectors,contrast,count,normalize,project,entrance,
                           text,save_ev,save,pack,digest,STAGES,Path)
from network35 import tri,Spec
from route35 import Route,Routing,Dual
from corpus35 import unpack
import argparse,math
HIDDEN=ROOT/'implicit_cues'
OUTPUT=OUT/'displacement'
TAGS=('ctx','flat','paired','float_in','float_both')
METRICS=('whole','displacement','continuous')
LOCK=OUT/'deviation-lock.json'

class DifferenceHead:
    """One correlation matrix for one response direction per dimension.

    The training mean is updated AFTER a real response. A fixed recoding of
    the averaged signal into trits is not needed until the prediction port.
    """
    def __init__(self,batch=1,dim=1024,dest=256):
        self.n=0
        self.mu=t.zeros(batch,1,dim)
        self.center=t.zeros(batch,1,dest)
        self.cov=t.zeros(batch,dim,dest)

    @t.no_grad()
    def observe(self,k,v):
        if k.shape!=self.mu.shape or v.shape!=self.center.shape:
            raise ValueError('One observed pair per world')
        self.n+=1
        left=k-self.mu
        self.mu.add_(left/self.n)
        self.center.add_((v-self.center)/self.n)
        # (x - old mean) times (y - new mean); valid even on the first step.
        self.cov.addcmul_(left.mT,v-self.center)

    def predict(self,key,center=True):
        if center:
            return (key-self.mu)@self.cov
        # Exactly the uncentered outer-product sum, no second learned tensor.
        return key@self.cov + ((key@self.mu.mT)*self.n)*self.center

    def clone(self):
        b=DifferenceHead(len(self.mu),self.mu.shape[-1],self.center.shape[-1])
        b.mu,b.center,b.cov=self.mu.clone(),self.center.clone(),self.cov.clone()
        b.n=self.n
        return b

def material():
    allrows=np.array(json.loads((HIDDEN/'cues.json').read_text()))
    assert allrows.shape==(24,3)
    u=allrows[:,1:].flatten()
    assert len(set(u))==48 and not set(text())&set(u)
    assert len(set(allrows[:,0]))==24
    return u

def encode():
    sys.path.insert(0,str(R/'28'))
    from lab import Encoder,CHECKS
    enc=Encoder()
    u=material()
    z=np.stack([enc(s).numpy() for s in u])
    save_ev(HIDDEN,'cache',dict(text=u,raw=z,checks=json.dumps(CHECKS)))

def bank():
    raw,_=vectors()
    with np.load(HIDDEN/'cache.npz') as f:
        assert np.array_equal(f['text'],material())
        combined=t.cat((raw,t.tensor(f['raw'])))
    assert combined.shape==(120,512) and t.isfinite(combined).all()
    return combined,entrance(combined)[1]

def held_inputs(fold,seed):
    # 8 explicit held-out topics then 8 mutually disjoint implicit topics.
    original=data(fold,seed)[2]
    implicit=np.random.default_rng(35874).permutation(24).reshape(3,8)[fold]
    return np.r_[original,72+(2*implicit[:,None]+np.arange(2)).flatten()]

def quant(p):
    return tri(normalize(p)*math.sqrt(p.shape[-1]))

def paired_read(x,test):
    return np.stack([contrast(m,test) for m in x.split(16,dim=1)])

@t.no_grad()
def run_one(tag,seed,fold,z):
    q,y,_,readout,rein=data(fold,seed)
    inp=held_inputs(fold,seed)
    spec=Route(context=256 if tag=='ctx' else 0,paired=tag=='paired')
    net=Dual(Routing(spec,seed),4)
    code=project(z,spec,seed)
    values=z if tag=='float_both' else net.c.content(code)
    via_float=tag.startswith('float')
    mem=DifferenceHead(4,512 if via_float else 1024,values.shape[1])
    keys=[]
    actual=[]
    def key(subject,ids):
        if via_float: return z[ids].expand(4,-1,-1)
        x=code[ids].expand(4,-1,-1)
        return normalize(subject.predict(x).key)
    def update(obj,head,j,flip,learn=True):
        x=int(q[j])
        r=y[:,j,None]^flip
        if learn:
            k=key(obj,[x])
            head.observe(k,values[r])
            keys.append(k)
            actual.append(values[r])
        # This probe borrows only the existing state transition.
        obj.observe(code[x].expand(4,1,-1),code[r],learn=False)
    def check():
        k,v=t.cat(keys,1).double(),t.cat(actual,1).double()
        assert mem.n==len(keys)
        cx=k-k.mean(1,keepdim=True)
        cy=v-v.mean(1,keepdim=True)
        assert t.allclose(mem.mu.double(),k.mean(1,keepdim=True),rtol=0,atol=1.e-6)
        assert t.allclose(mem.center.double(),v.mean(1,keepdim=True),rtol=0,atol=1.e-6)
        assert t.allclose(mem.cov.double(),cx.mT@cy,rtol=0,atol=2.e-5)
        assert t.allclose(mem.predict(k.float(),False).double(),k@(k.mT@v),
                          rtol=0,atol=5.e-5)
    def read(obj,head):
        k=key(obj,inp)
        p=head.predict(k)
        b=quant(p)
        plain=head.predict(k,False)
        # No label until here. The float-both reference is fully continuous.
        whole=plain if tag=='float_both' else quant(plain)
        margin=np.stack([paired_read(sig,values[readout]) for sig in (whole,b,p)])
        return margin,b.to(t.int8).numpy()
    for i in range(32): update(net,mem,i,0)
    check()
    rows=[read(net,mem)]
    cold=net.clone()
    cold.m.zero_()
    rows.append(read(cold,mem))
    flow=net.clone()
    for i in rein[:32]: update(flow,mem,i,1,False)
    rows.append(read(flow,mem))
    for n,i in enumerate(rein,1):
        update(net,mem,i,1)
        if n in (4,8,16,32,64):
            if n in (32,64): check()
            rows.append(read(net,mem))
    return tuple(np.stack(col) for col in zip(*rows))

def run_reference(raw):
    batch=[]
    for seed in SEEDS:
        for fold in range(3):
            q,y,_,_,_=data(fold,seed)
            query=held_inputs(fold,seed)
            sim=normalize(raw[query])@normalize(raw[q]).T
            signed=t.tensor(1-2*(y%2),dtype=t.float32)
            nn=signed[:,sim.argmax(-1)]
            center=(sim@signed.T/16).T
            result=t.stack((nn,center)).reshape(2,4,2,8,2).transpose(1,2)
            batch.append(result.numpy())
    return np.stack(batch).reshape(5,3,2,2,4,8,2)

def anchor(z):
    # Reuse the original point predictor (RLS linear context key).
    batch=[]
    for seed in SEEDS:
        for fold in range(3):
            q,y,_,held,_=data(fold,seed)
            net=make('rls_linear',seed,4)
            code=project(z,net.spec,seed)
            for x,r in zip(q,y.T):
                net.observe(code[x].expand(4,1,-1),code[r[:,None]])
            inp=held_inputs(fold,seed)
            pred=net.predict(code[inp].expand(4,-1,-1))
            b=net.c.code(pred.drive)
            value=net.c.content(code[held])
            batch.append(paired_read(b,value))
    a=np.stack(batch).reshape(5,3,2,4,8,2)
    with np.load(FOLDER/'rls_linear.npz') as o:
        assert np.allclose(o['margin'][:,:,0],a[:,:,0],rtol=0,atol=1.e-6)
    return a

def solve(tag,z):
    vals=[run_one(tag,s,k,z) for s in SEEDS for k in range(3)]
    margins,b=(np.stack(g).reshape(5,3,*g[0].shape) for g in zip(*vals))
    return dict(margins=margins,B=pack(b))

def audit(ev,tag,z):
    d=512 if tag=='float_both' else 256
    b=unpack(ev['B'],d)
    for i,s in enumerate(SEEDS):
        s0=make('delta_dual',s)
        v=z if tag=='float_both' else s0.c.content(project(z,s0.spec,s))
        for k in range(3):
            test=v[data(k,s)[3]]
            for j in range(len(STAGES)):
                a=paired_read(t.tensor(b[i,k,j]).float(),test)
                assert np.allclose(a,ev['margins'][i,k,j,1],rtol=0,atol=1.e-7)
    if tag!='ctx':
        assert np.array_equal(b[:,:,0],b[:,:,1]) and np.array_equal(b[:,:,0],b[:,:,2])

def study(output,verify=False):
    raw,z=bank()
    output.mkdir(exist_ok=True,parents=True)
    report={}
    for tag in TAGS:
        if verify:
            with np.load(output/(tag+'.npz')) as f: ev=dict(f)
        else:
            ev=solve(tag,z)
            save_ev(output,tag,ev)
        audit(ev,tag,z)
        a=ev['margins']
        report[tag]={}
        for k,metric in enumerate(METRICS):
            for h,cue in enumerate(('explicit','implicit')):
                r={stage:count(a[:,:,j,k,h]) for j,stage in enumerate(STAGES)}
                report[tag][cue+'_'+metric]=r
                print(tag,cue,metric,*[round(100*r['start'][m],2) for m in
                      ('single','four','shuffled_four','interaction')],flush=True)
    ext=run_reference(raw)
    if verify:
        with np.load(output/'references.npz') as x:
            assert np.array_equal(ext,x['ext'])
            rls=x['rls']
    else:
        rls=anchor(z)
        save_ev(output,'references',dict(ext=ext,rls=rls))
    for name,b in [('nearest',ext[:,:,0]),('centroid',ext[:,:,1]),('rls_linear',rls)]:
        report[name]={k:count(b[:,:,j]) for j,k in enumerate(('explicit','implicit'))}
        print(name,*[round(report[name][k]['four']*100,2) for k in ('explicit','implicit')])
    save(output/'scores.json',report)

def seal():
    files=['DEVIATION-PLAN.md','deviation35.py','inclination35.py','route35.py',
           'overlap35.py','transfer_cues/cache.npz','network35.py','corpus35.py']
    return {f:digest(ROOT/f) for f in files}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('lock','encode','run','audit'))
    p.add_argument('--out',type=Path,default=OUTPUT)
    args=p.parse_args()
    if args.action=='lock':
        save(LOCK,seal())
        print(digest(LOCK))
    else:
        assert json.loads(LOCK.read_text())==seal()
        if args.action=='encode': encode()
        else: study(args.out,args.action=='audit')
