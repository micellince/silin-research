"""Exercise the actual runner with a recording double, then compare RLS to a batch fit."""
from archive import ROOT, Q, MODES, CASES, TAGS, SEEDS, design, np, json
from types import SimpleNamespace
from unittest.mock import patch
import sys
sys.path.insert(0,str(ROOT))
import mixed35 as m
from overlap35 import make, VARIANTS
from context.experiment import inputs
from torch import no_grad
t=m.t


class Trace:
    """Inputs are row numbers only for this wiring check, never for learning."""
    def __init__(self,rows,perm,mode):
        self.turn=self.tests=self.prefix=0
        self.m=t.zeros(4,1,1)
        self.c=self
        self.rows,self.perm,self.mode=rows,perm,mode
        self.step=3 if mode=='interrupted' else 2
        self.length=80*self.step
        self.final=self.length if mode=='continuous' else self.step
        self.archive=0

    def observe(self,x,y,learn=True):
        q,r=x.flatten().numpy(),y.flatten().numpy()
        if self.turn < self.length:
            assert learn
            episode,offset=divmod(self.turn,self.step)
            expected=self.turn if self.mode=='continuous' else offset
            assert (self.m==expected).all()
            a,b,c=self.rows[:,episode].T
            if offset==0: assert (q==280).all() and (r==281+b).all()
            elif offset==self.step-1: assert (q==a).all() and (r==220+c).all()
            else: assert (q==290).all() and (r==291).all()
        else:
            assert not learn
            case=CASES[self.tests//2]
            start=self.final if case=='end' else 0
            assert self.turn==self.length+self.prefix and (self.m==start+self.prefix).all()
            if self.prefix==0:
                shift={'cue_near':3,'cue_casual':6}.get(case,0)
                assert (q==280).all() and (r==281+shift+self.tests%2).all()
            else: assert case=='after' and (q==290).all() and (r==291).all()
            self.prefix+=1
        self.turn+=1
        self.m+=1

    def content(self,y):
        assert self.turn==self.length and (y.flatten().numpy()==220+self.perm).all()
        self.archive+=1
        return y

    def ask(self,x,contents,cold=False):
        case=CASES[self.tests//2]
        assert cold==(case=='cold') and self.prefix==1+(case=='after')
        assert self.archive==1 and (contents.flatten().numpy()==220+self.perm).all()
        assert (x[...,0].numpy()==Q+{'q_near':60,'q_casual':120}.get(case,0)).all()
        self.tests+=1
        self.prefix=0
        top=t.ones((4,40))
        scores=t.zeros((4,40,60))
        scores[:,:,7]=1.
        return SimpleNamespace(A=x,B=x,scores=scores,margin=top,top=top,choice=top*7)


def boundary():
    assert list(VARIANTS)==TAGS and list(m.TRAIN)==MODES and list(m.CASES)==CASES
    counts=dict(training_turns=0,probe_prefix_turns=0,probe_queries=0)
    for seed in SEEDS:
        fixture=design(seed)
        assert all(np.array_equal(a,b) for a,b in zip(fixture,m.design(seed)))
        rows,_,_,perm=fixture
        for mode in MODES:
            agent=Trace(rows,perm,mode)
            ids=t.arange(292,dtype=t.float32).reshape(-1,1)
            with patch.object(m,'make',return_value=agent):
                obj=m.train('rls_dual',seed,ids,mode)
                ix,*_=m.probe(obj,ids,perm)
            assert obj.tests==16 and obj.turn==obj.length and (obj.m==obj.final).all()
            assert (ix==perm[7]).all()
            counts['training_turns']+=4*obj.length
            counts['probe_prefix_turns']+=4*18
            counts['probe_queries']+=ix.size
    return counts


def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)


def batch(k,r,ridge,alpha):
    # n is far smaller than 1024. Use the dual form of the batch ridge fit.
    n=len(k)
    b=np.linalg.solve(k@k.T+ridge*np.eye(n),k)
    W=b.T@r
    P=np.eye(k.shape[1])-k.T@b
    y=unit(r)
    D=np.eye(r.shape[1])-y.T@np.linalg.solve(y@y.T+np.eye(n)/alpha,y)
    return W,P,D


def check(tag,z,seed):
    rows,_,_,perm=design(seed)
    net=make(tag,seed,4)
    blocks=rows[:,:6]
    keys,targets=[],[]
    for episode in range(12):
        # The same six queries appear twice, once under each cue.
        chosen=[]
        for story in range(4):
            q,c,r=blocks[story,episode%6]
            chosen.append(rows[story,(rows[story,:,0]==q)&(rows[story,:,1]==(c^(episode//6)))][0])
        q,c,r=np.stack(chosen).T
        net.m.zero_()
        for x,y in [(z[280].expand(4,1,-1),z[281+c,None]),(z[q,None],z[220+r,None])]:
            prediction=net.predict(x)
            keys.append(unit(prediction.key[:,0].numpy().astype(float)))
            targets.append(net.c.content(y)[:,0].numpy().astype(float))
            obs=net.observe(x,y)
            assert t.equal(obs['forecast'],prediction.A)
    errors={'weights':0.,'P':0.,'decoder':0.}
    for story in range(4):
        W,P,D=batch(np.stack(keys)[:,story],np.stack(targets)[:,story],net.ridge,net.spec.read_eta)
        for name,reference in zip(errors,[W,P,D]):
            err=float(np.abs(getattr(net,name)[story].numpy()-reference).max())
            errors[name]=max(errors[name],err)
    assert max(errors.values())<5.e-5,(tag,errors)
    snap=net.clone()
    x=z[Q].expand(4,-1,-1)
    bank=net.c.content(z[220:280])
    full=net.ask(x,bank)
    empty=net.ask(x,bank[:0])
    alt=net.ask(x,bank[perm])
    for a in ('A','B'):
        assert t.equal(getattr(full,a),getattr(empty,a)) and t.equal(getattr(alt,a),getattr(full,a))
    assert (empty.choice==-1).all() and t.allclose(full.scores[...,perm],alt.scores,atol=1e-6,rtol=0)
    m.probe(net,z,perm)
    assert net.turn==snap.turn
    assert all(t.equal(getattr(net,k),getattr(snap,k)) for k in ('m','weights','P','decoder'))
    return errors


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    with no_grad():
        log=boundary()
        seed=SEEDS[0]
        code=inputs().project(seed,1024,True)
        log['batch_comparison']=dict(seed=seed,episodes=12,turns=24,stories=4,
            max_abs={tag:check(tag,code,seed) for tag in TAGS if VARIANTS[tag][1] is not None})
        print(json.dumps(log,indent=2))
