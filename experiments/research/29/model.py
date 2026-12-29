"""Silin 29. Reuse the previous training and scoring routines without editing them."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '28'))
from network import Net, pair, nn, t, F, B, Data, unit, tri, TH

# The input, latent grid, and key dimensions are independent. The two
# personalized readouts see the same features. No individual ID is an input.
#               input side, latent side, key side, kernel, mean-pool
GRIDS = dict(tile=(6,12,6,5,True), small=(6,6,6,5,False),
             small3=(6,6,6,3,False), direct=(6,12,6,5,False),
             native=(12,12,6,5,False), large=(12,12,12,5,False))
MODES = ('F73','T73','F50','T50','last')
RUNS = [(g,m) for g in GRIDS for m in MODES if g=='tile' or m in ('F73','F50','T50')]


def coordinates(d):
    # Fit on exactly the same 240 messages as study 28. Only the count of
    # retained coordinates changes. Fix PCA column signs before quantization.
    train = d.raw[:,:60].reshape(-1,512) - d.mu
    _,s,vt = t.linalg.svd(train,full_matrices=False)
    basis = vt[:144].T
    sign = basis[basis.abs().argmax(0),t.arange(144)].sign()
    proj = (basis*sign).contiguous()
    assert t.equal(proj[:,:36],d.proj)
    return proj, s


def data(grid):
    d = Data()
    ins, _, outs, _, _ = GRIDS[grid]
    proj, _ = coordinates(d)
    d.inproj = proj[:,:ins**2].contiguous()
    d.ins = ins
    # fit() reads d.code for input, d.z for the next-message target,
    # d.keys for the lookup. native deliberately decouples these widths.
    x = unit((d.raw-d.mu) @ d.inproj) * ins
    if ins == 6:
        assert t.equal(x,d.z)
    d.code = tri(x)
    if outs == 12:
        d.z = x
        d.keys = d.code[d.owner,d.date,0]
    assert d.keys.shape == (42, outs**2)
    assert d.keys.unique(dim=0).shape == d.keys.shape
    return d


class Trial(Net):
    def __init__(self, grid, mode):
        nn.Module.__init__(self)
        assert mode in MODES
        ins, side, outs, k, self.pool = GRIDS[grid]
        self.mode = mode
        self.n = n = side**2
        self.hard = self.predict = True
        self.steps = 3
        self.k = k
        self.spec = dict(steps=self.steps,k=k,predict=True)
        # Each site has its own FP32 neighborhood weights and a zero sentinel.
        idx = t.arange(1,n+1).float().reshape(1,1,side,side)
        adj = F.unfold(idx,k,padding=k//2)[0].T.long()-1
        self.register_buffer('nb',adj.remainder(n+1).contiguous())
        tile = t.arange(36).reshape(6,6).repeat_interleave(2,0).repeat_interleave(2,1).flatten()
        self.register_buffer('up',tile if ins!=side else t.arange(n))
        self.w = nn.Parameter(pair(lambda g:t.randn((n,k*k),generator=g)*(.30/k)))
        width = outs**2
        read = t.eye(width).repeat(B,1,1)
        pred = pair(lambda g:t.randn(width,width,generator=g)*.10)
        if n==144 and not self.pool and width==36:
            # Same initial linear map as 2x2 means then the two 36x36
            # heads. After step zero all four rows have independent updates.
            read = read[:,tile,:]*.25
            pred = pred[:,tile,:]*.25
        self.decode = nn.Parameter(read)
        self.forecast = nn.Parameter(pred)

    def advance(self,h,z,trace=None):
        u = z[:,self.up]
        drive = .82*u + .32*self.signal(h)
        state = self.signal(h)
        for _ in range(self.steps):
            nbr = F.pad(state,(0,1))[:,self.nb]
            a = drive + (nbr*self.w).sum(2)
            state = self.signal(a)
            if trace is not None:
                trace.append(state)
        if self.mode=='last':
            nxt = state
        else:
            # This candidate is temporary. Only nxt crosses a message boundary.
            candidate = (.73*h + .27*t.tanh(a) if self.mode.endswith('73')
                         else .5*h + .5*t.tanh(a))
            nxt = self.signal(candidate) if self.mode.startswith('T') else candidate
        if self.mode=='T73':
            # Absorbing state: no real dependence on the input from a zero
            # start. An unrolled STE here produced fictitious exploding gradients.
            nxt = nxt.detach()
        local = state.reshape(-1,6,2,6,2).mean((2,4)).flatten(1) if self.pool else state
        return nxt,local,state

    def roll(self,seq,h=None):
        if h is None:
            h = seq.new_zeros((len(seq),self.n))
        return super().roll(seq,h)
