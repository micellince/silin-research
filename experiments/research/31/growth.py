"""Silin 31: stable cell IDs, expanding two-dimensional neighborhoods.

The core uses one width. The readout may have a wider output. Flat data uses
cell-ID order, NOT raster order once a new ring is added. No past experience
is invented when attaching fresh cells.
"""
import sys
from pathlib import Path
from functools import lru_cache
from copy import deepcopy

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
sys.path.insert(0,str(HERE.parent/'30'))
from model import (t, F, nn, SEEDS, unit, tri, symbol, learn_one, init,
                   objective, gradient_step, distances, Silin, StateEncoder,
                   Predictor, MemoryDecoder, load as load30, K)

def size(side):
    if not isinstance(side,int) or side<6 or side%3:
        raise ValueError('Expected a multiple of 3, at least 6')
    return side**2


@lru_cache(None)
def layout(side):
    """Raster cell -> ID. Ring order never changes for an existing cell."""
    n=size(side)
    if side==6:
        return t.arange(n).view(side,side)
    idx=t.full((side,side),-1,dtype=t.long)
    start=1 if (side//3)%2 else 2
    idx[start:start+side-3,start:start+side-3]=layout(side-3)
    idx[idx<0]=t.arange((side-3)**2,n)
    return idx


def matrix(flat,side):
    if flat.size(-1)!=size(side):
        raise ValueError('Inconsistent snapshot width')
    return flat[...,layout(side)]


def pad(tensor,new_side):
    n=size(new_side)
    if n<tensor.size(-1):
        raise ValueError('Cannot truncate an existing individual')
    return F.pad(tensor,(0,n-tensor.size(-1)))


@lru_cache(maxsize=16)
def projection(side):
    # Each new ring senses a DIFFERENT projection of the same frozen BGE
    # observation. No re-fit or renormalization of earlier coordinates.
    gen=t.Generator().manual_seed(31000+side)
    return t.randn(512,side**2-(side-3)**2,generator=gen)


def encode(raw,axes,side):
    size(side)
    centered=raw-axes['center']
    original=tri(6*unit(centered@axes['basis']))
    if side==6:
        return original
    x=unit(centered)
    return t.cat([original]+[tri(x@projection(s)) for s in range(9,side+1,3)],-1)


class Neighborhood(nn.Module):
    def __init__(self,seeds,side,offset):
        super().__init__()
        self.w=init([s+offset for s in seeds],size(side),K*K,scale=.022)
        raster=layout(side)
        grid=(raster+1).float().view(1,1,side,side)
        ids=F.unfold(grid,K,padding=K//2)[0].T.long()
        self.register_buffer('idx',ids[raster.flatten().argsort()].contiguous())

    def forward(self,x):
        return (F.pad(x,(1,0))[:,:,self.idx]*self.w[:,None]).sum(-1)


class GrowingEncoder(StateEncoder):
    def __init__(self,seeds,side):
        nn.Module.__init__(self)
        self.sense=Neighborhood(seeds,side,101)
        self.history=Neighborhood(seeds,side,102)
        self.assimilate=Neighborhood(seeds,side,103)
        self.gates=init([s+104 for s in seeds],size(side),2,scale=.012)
        self.bias=nn.Parameter(t.zeros(len(seeds),1,2))


class GrowingPredictor(Predictor):
    def __init__(self,seeds,side):
        nn.Module.__init__(self)
        self.a=Neighborhood(seeds,side,201)
        self.b=Neighborhood(seeds,side,202)


class GrowingMemory(MemoryDecoder):
    def __init__(self,seeds,side,decoder_side):
        nn.Module.__init__(self)
        self.w=nn.Parameter(t.eye(size(side),size(decoder_side)).repeat(len(seeds),1,1))


class GrowNet(Silin):
    def __init__(self,seeds=SEEDS,side=6,decoder_side=None):
        nn.Module.__init__(self)
        self.seeds=tuple(seeds)
        self.side=side
        self.n=size(side)
        self.decoder_side=side if decoder_side is None else decoder_side
        self.m=size(self.decoder_side)
        self.online=GrowingEncoder(self.seeds,side)
        self.predictor=GrowingPredictor(self.seeds,side)
        self.memory=GrowingMemory(self.seeds,side,self.decoder_side)
        self.teacher=deepcopy(self.online).requires_grad_(False)

    def blank(self,n=1):
        return self.online.bias.new_zeros(len(self.seeds),n,self.n)

    def subset(self,indices):
        copy=GrowNet([self.seeds[i] for i in indices],self.side,self.decoder_side)
        source=dict(self.named_parameters())
        with t.no_grad():
            for name,p in copy.named_parameters():
                p.copy_(source[name][indices])
        return copy.train(self.training)

    def store(self,path):
        t.save(dict(seeds=list(self.seeds),side=self.side,decoder_side=self.decoder_side,weights=self.state_dict()),path)


def load(path):
    meta=t.load(path,map_location='cpu',weights_only=True)
    net=GrowNet(meta['seeds'],meta.get('side',6),meta.get('decoder_side'))
    net.load_state_dict(meta['weights'])
    return net.eval()


@t.no_grad()
def grow(net,new_side,new_decoder_side=None):
    """Attach silent incoming connections to old cells, never reset weights.

    In the old 5x5 border, weights that only multiplied padding were never
    live connections. Set these to zero if the new ring makes them live.
    New cells can read old neighbors right away. Future gradients can enable
    the reverse direction. EMA parameters are migrated separately.
    """
    old=getattr(net,'side',6)
    old_read=getattr(net,'decoder_side',old)
    read=new_side if new_decoder_side is None else new_decoder_side
    size(read)
    size(new_side)
    if new_side<old or read<old_read or (new_side,read)==(old,old_read):
        raise ValueError('Growth must add cells without removing any')
    if new_side>old+3 or read>old_read+3:
        step=grow(net,min(old+3,new_side),min(old_read+3,read))
        return grow(step,new_side,read)
    bigger=GrowNet(net.seeds,new_side,read)
    n=old*old
    source=dict(net.named_parameters())
    old_modules=dict(net.named_modules())
    new_modules=dict(bigger.named_modules())
    for name,dst in bigger.named_parameters():
        src=source[name]
        if name=='memory.w':
            dst.zero_()
            dst[:,:n,:old_read**2].copy_(src)
        elif name.endswith('.gates'):
            dst.zero_()
            dst[:,:n].copy_(src)
        elif name.endswith('.bias'):
            dst.copy_(src)
        else:
            key=name.rsplit('.',1)[0]
            i=old_modules[key].idx
            j=new_modules[key].idx[:n]
            assert ((i==0)|(i==j)).all()
            dst[:,:n].copy_(src)
            dst[:,:n].masked_fill_(((i==0)&(j!=0))[None],0)
    return bigger.train(net.training)


def grow_optimizer(old_opt,old,new):
    """Transfer Adam moments by stable ID including both axes of Memory."""
    keys={id(p):k for k,p in old.named_parameters()}
    params=dict(new.named_parameters())
    groups=[]
    for group in old_opt.param_groups:
        groups.append({**group,'params':[params[keys[id(p)]] for p in group['params']]})
    opt=type(old_opt)(groups)
    for p,state in old_opt.state.items():
        nxt=params[keys[id(p)]]
        for name,value in state.items():
            if not t.is_tensor(value) or not value.ndim:
                opt.state[nxt][name]=deepcopy(value)
            else:
                expanded=t.zeros_like(nxt)
                expanded[tuple(slice(n) for n in value.shape)].copy_(value)
                key=keys[id(p)].rsplit('.',1)[0]
                module=dict(old.named_modules())[key]
                if hasattr(module,'idx'):
                    new_ids=dict(new.named_modules())[key].idx[:old.n]
                    expanded[:,:old.n].masked_fill_(((module.idx==0)&(new_ids!=0))[None],0)
                opt.state[nxt][name]=expanded
    return opt
