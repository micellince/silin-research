"""A bank of independent 12x12 recurrent maps. Batch axis = seed × person.
No person ID enters any activation. Each pair starts from an exact weight clone.
"""
from lab import *
from torch import nn

# spread and center are controls on the connector; each call resets the
# within-query iteration, but the trial state can carry across experiences.
SPEC={
 'C':dict(steps=1,hard=False),
 'D':dict(steps=1),
 'E2':dict(steps=2),'E3':dict(steps=3),'E5':dict(steps=5),
 'F':dict(steps=3,predict=True),'G':dict(steps=3,predict=True,shuffle=True),
 'C3':dict(steps=3,hard=False),
 'Ffloat':dict(steps=3,predict=True,hard=False),
 'F7':dict(steps=3,predict=True,k=7),
 'Fshare':dict(steps=3,predict=True,share=True),
 'Fperm':dict(steps=3,predict=True,spread=True),
 'Fcenter':dict(steps=3,predict=True,k=1),
 'Fread':dict(steps=3,predict=True,freeze=True),
}
EPOCHS=30
LR=.017
AUX=.6
B=len(SEEDS)*2

def pair(init):
    return t.stack([init(t.Generator().manual_seed(s)) for s in SEEDS]).repeat_interleave(2,0)

class Net(nn.Module):
    def __init__(self,spec):
        super().__init__()
        self.spec=spec
        self.hard=spec.get('hard',True)
        self.steps=spec['steps']
        self.k=k=spec.get('k',5)
        self.predict=spec.get('predict',False)
        # An inactive sentinel (144) pads the edges. A fixed spatial
        # permutation preserves degrees, topology and parameter count.
        pp=t.arange(144)
        if spec.get('spread'):
            pp=t.randperm(144,generator=t.Generator().manual_seed(83))
        adj=F.unfold((pp+1).float().view(1,1,12,12),k,padding=k//2)[0].T.long()-1
        self.register_buffer('nb',adj[pp.argsort()].remainder(145).contiguous())
        self.register_buffer('up',t.arange(36).reshape(6,6).repeat_interleave(2,0).repeat_interleave(2,1).flatten())
        v=pair(lambda gen:t.randn((1 if spec.get('share') else 144,k*k),generator=gen)*(.30/k))
        self.w=nn.Parameter(v,requires_grad=not spec.get('freeze',False))
        self.decode=nn.Parameter(t.eye(36).repeat(B,1,1))
        self.forecast=nn.Parameter(pair(lambda gen:t.randn(36,36,generator=gen)*.10))
    def signal(self,x):
        if not self.hard: return t.tanh(x)
        return quant(x) if t.is_grad_enabled() else tri(x)
    def advance(self,h,z,trace=None):
        # z is already ternary for a discrete network. Keep internal slow
        # state continuous, but only communicate quantized signals.
        u=z[:,self.up]
        drive=.82*u+.32*self.signal(h)
        state=self.signal(h)
        for _ in range(self.steps):
            nbr=F.pad(state,(0,1))[:,self.nb]
            a=drive+(nbr*self.w).sum(2)
            state=self.signal(a)
            if trace is not None: trace.append(state)
        # Predictive query is read before incorporating the reply.
        # A bounded, low-pass history only advances on a committed message.
        h_new=.73*h+.27*t.tanh(a)
        local=state.reshape(-1,6,2,6,2).mean((2,4)).flatten(1)
        return h_new,local,state
    def heads(self,features):
        code=self.signal(t.bmm(features,self.decode))
        pred=t.bmm(features if self.predict else features.detach(),self.forecast)
        return code,unit(pred)
    def roll(self,seq,h=None):
        if h is None: h=seq.new_zeros((len(seq),144))
        all_local=[]
        for z in seq.unbind(1):
            h,feat,_=self.advance(h,z)
            all_local.append(feat)
        codes,forecasts=self.heads(t.stack(all_local,dim=1))
        return h,codes,forecasts

def doubled(x):
    return x.repeat((len(SEEDS),)+(1,)*(x.ndim-1))

def schedule(spec):
    j=t.arange(60).repeat(B,1)
    if spec.get('shuffle'):
        j=pair(lambda g:t.randperm(60,generator=g))
    return j

def fit(d,name,net,epochs=EPOCHS):
    order=schedule(net.spec)
    row=t.arange(B)[:,None]
    x=doubled(d.code if net.hard else d.z)[row,order].flatten(1,2)
    y=doubled(d.z)[row,order].flatten(1,2)
    gold=doubled(d.gold)[row,order]
    known=d.known[order]
    bank=unit(d.keys if net.hard else d.lookup['z'])
    opt=t.optim.Adam(net.parameters(),lr=LR)
    log=[]
    for epoch in range(epochs):
        opt.zero_grad(set_to_none=True)
        _,codes,pred=net.roll(x)
        scores=unit(codes[:,::2])@bank.T
        logprobs=(scores*10).masked_fill(~known,-1e4).log_softmax(-1)
        match=-(logprobs*gold).sum((1,2))/gold.sum((1,2))
        aux=1-(pred[:,:-1]*unit(y[:,1:])).sum(-1).mean(1)
        # No reductions across people in the computation graph apart from
        # summing their independent losses for one backward traversal.
        (match+AUX*aux).sum().backward()
        if epoch==0:
            assert net.decode.grad.abs().max()>0
            if net.w.requires_grad: assert net.w.grad.abs().max()>0
        for p in net.parameters():
            if p.grad is not None: p.grad.clamp_(-.4,.4)
        opt.step()
        log.append(dict(epoch=epoch+1,loss=match.detach().tolist(),pred=aux.detach().tolist()))
    return log

def train(names=None):
    d=Data()
    for name in names or SPEC:
        tic=time.perf_counter()
        net=Net(SPEC[name])
        log=fit(d,name,net)
        assert all(t.isfinite(p).all() for p in net.parameters())
        (OUT/'models').mkdir(exist_ok=True)
        t.save(net.state_dict(),OUT/'models'/f'{name}.pt')
        sec=time.perf_counter()-tic
        save(f'models/{name}.json',dict(name=name,spec=SPEC[name],seconds=sec,epochs=log))
        print(name,round(sec,2),np.mean(log[0]['loss']).round(2),np.mean(log[-1]['loss']).round(2),flush=True)

def restore(name):
    net=Net(SPEC[name])
    net.load_state_dict(t.load(OUT/'models'/f'{name}.pt',weights_only=True,map_location='cpu'))
    return net.eval()

if __name__=='__main__': train(sys.argv[1:])
