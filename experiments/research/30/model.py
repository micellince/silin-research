"""One 6x6 ternary protocol. Batch axis 0 indexes independent individuals.
No text, labels, timestamps or record numbers enter the cognitive circuit.
The training-only teacher is never consulted by query() or observe().
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
sys.path.insert(0, str(ROOT.parent/'28'))
from lab import t, F, tri, quant, unit, SEEDS, TH
from torch import nn
from copy import deepcopy

SIDE = 6
N = SIDE**2
K = 5
DECAY = .96


def symbol(v):
    # Quantize during both training and inference. Only its backward rule
    # uses the clipped straight-through approximation inherited from 28.
    return quant(v) if t.is_grad_enabled() else tri(v)


def init(seeds,*shape,scale=.01):
    return nn.Parameter(t.stack([t.randn(shape, generator=t.Generator().manual_seed(s))*scale
                                 for s in seeds]))


class Local(nn.Module):
    """A separate 5x5 neighborhood for every site, no wrap around."""
    def __init__(self,seeds,offset):
        super().__init__()
        self.w = init([s+offset for s in seeds],N,K*K,scale=.022)
        grid = t.arange(1,N+1).float().view(1,1,SIDE,SIDE)
        self.register_buffer('idx', F.unfold(grid,K,padding=K//2)[0].T.long().contiguous())

    def forward(self,x):
        # x is [people, independent sequences, site]. Index 0 is silent.
        return (F.pad(x,(1,0))[:,:,self.idx]*self.w[:,None]).sum(-1)


class StateEncoder(nn.Module):
    def __init__(self,seeds):
        super().__init__()
        self.sense = Local(seeds,101)
        self.history = Local(seeds,102)
        self.assimilate = Local(seeds,103)
        self.gates = init([s+104 for s in seeds],N,2,scale=.012)
        self.bias = nn.Parameter(t.zeros(len(seeds),1,2))

    def current(self,h,x):
        # Two continuous gains depend on the message itself. Neither is
        # preserved. No cell or gate is assigned an object or time label.
        gain = t.tanh(t.bmm(x,self.gates)+self.bias)
        a = (.81+gain[:,:,:1])*x + (.31+1.45*gain[:,:,1:])*h
        return symbol(a+self.sense(x)+self.history(h))

    def observed(self,z,y):
        # The AFTER image must incorporate the actual reply, not a forecast.
        return symbol(.71*z+.51*y+self.assimilate(y))

    def forward(self,h,x,y):
        return self.observed(self.current(h,x),y)


class Predictor(nn.Module):
    def __init__(self,seeds):
        super().__init__()
        self.a,self.b = Local(seeds,201),Local(seeds,202)

    def forward(self,z):
        u = symbol(.76*z+self.a(z))
        return symbol(.68*u+self.b(u))


class MemoryDecoder(nn.Module):
    """The only decoder. Single input: one predicted snapshot per example."""
    def __init__(self,seeds):
        super().__init__()
        self.w = nn.Parameter(t.eye(N).repeat(len(seeds),1,1))

    def forward(self,predicted):
        return symbol(t.bmm(predicted,self.w))


class Silin(nn.Module):
    def __init__(self,seeds=SEEDS):
        super().__init__()
        self.seeds = tuple(seeds)
        self.online = StateEncoder(seeds)
        self.predictor = Predictor(seeds)
        self.memory = MemoryDecoder(seeds)
        self.teacher = deepcopy(self.online).requires_grad_(False)

    def blank(self,n=1):
        return self.online.bias.new_zeros(len(self.seeds),n,N)

    def query(self,h,x):
        # Pure read. No reply, target or candidate bank available here.
        z = self.online.current(h,x)
        pred = self.predictor(z)
        return z,pred,self.memory(pred)

    def observe(self,h,x,y):
        return self.online(h,x,y)

    @t.no_grad()
    def target(self,h,x,y):
        return self.teacher(h.detach(),x,y)

    @t.no_grad()
    def update_teacher(self):
        for dst,src in zip(self.teacher.parameters(),self.online.parameters()):
            dst.mul_(DECAY).add_(src,alpha=1-DECAY)

    def subset(self,indices):
        """Copy whole individuals, including EMA weights. No shared storage."""
        net = Silin([self.seeds[i] for i in indices])
        source = dict(self.named_parameters())
        with t.no_grad():
            for name,p in net.named_parameters():
                p.copy_(source[name][indices])
        return net

    def store(self,path):
        t.save(dict(seeds=list(self.seeds),weights=self.state_dict()),path)


def load(path):
    meta = t.load(path,weights_only=True,map_location='cpu')
    net = Silin(meta['seeds'])
    net.load_state_dict(meta['weights'])
    return net.eval()


def distances(q,keys):
    return unit(q)@unit(keys).mT


def objective(pred,target):
    # Each example has an independent target. Variance is only used when
    # multiple examples from the SAME person are available in a batch.
    loss = 1-(unit(pred)*unit(target)).sum(-1).mean(1)
    if pred.size(1)>1:
        spread = (pred.var(1,unbiased=False)+1e-4).sqrt()
        loss = loss + .15*(.4-spread).relu().mean(1)
    return loss


def gradient_step(net,opt,loss):
    opt.zero_grad(set_to_none=True)
    loss.sum().backward()
    # Never clip across individuals. Shared norm clipping would couple them.
    for p in net.parameters():
        if p.grad is not None:
            if not t.isfinite(p.grad).all():
                raise FloatingPointError('Non-finite gradient')
            p.grad.clamp_(-.35,.35)
    opt.step()
    net.update_teacher()


def learn_one(net,h,x,y,lr=.002):
    """One complete experience. No label or retrieval answer is required.
    Returned h is what this individual observed BEFORE changing its weights.
    """
    assert x.shape==h.shape==y.shape and h.shape[1]==1
    with t.enable_grad():
        h = h.detach()
        z,p,_ = net.query(h,x)
        target = net.target(h,x,y)
        with t.no_grad():
            observed = net.online.observed(z,y)
        # Plain SGD has no hidden optimizer state to lose across restarts.
        opt = t.optim.SGD([*net.online.parameters(),*net.predictor.parameters()],lr=lr)
        loss = objective(p,target)
        gradient_step(net,opt,loss)
    return observed.detach(),loss.detach()
