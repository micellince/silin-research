"""A frozen prediction -> first decoding (relay) -> second decoding (choice).

The first axis represents separate individuals, *not* data pooled for training.
No persistent state, external reads or random sampling occur during forward().
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'31'))
from growth import t, nn, symbol, SEEDS

DEFAULT = tuple(s for s in SEEDS for _ in range(2))
MODES = ('direct','continuous','random','ternary')


def draws(seeds, offset, n, m):
    # Independent local RNGs. Same seed => bit-identical initial parameters.
    return t.stack([t.randn(n,m,generator=t.Generator().manual_seed(s+offset))
                    for s in seeds]) / n**0.5


class Relay(nn.Module):
    """Map 81 fixed cells to a recipient-specific input of arbitrary width."""
    def __init__(self, mode, seeds, width):
        super().__init__()
        self.mode = mode
        if mode != 'direct':
            init = draws(seeds, 32010, 81, width)
            if mode == 'random':
                self.register_buffer('w',init)
            else:
                self.w = nn.Parameter(init)

    def forward(self, a, correction=None):
        if self.mode == 'direct':
            return a
        z = t.bmm(a,self.w)
        if correction is not None:
            z = z + correction
        return z if self.mode=='continuous' else symbol(z)


class MemoryDecision(nn.Module):
    """Make a decision on candidate CONTENT. No candidate-specific weights.

    u rewards aligned signs or penalizes opposite signs, v can distinguish
    active overlap from silence. Neither u nor v is an externally chosen rank.
    """
    def __init__(self, seeds, width):
        super().__init__()
        self.w = nn.Parameter(draws(seeds,32020,width,225))
        self.u = nn.Parameter(t.ones(len(seeds),1,1,225))
        self.v = nn.Parameter(t.zeros(len(seeds),1,1,225))

    def forward(self, b, keys):
        q = symbol(t.bmm(b,self.w))
        overlap = q.unsqueeze(-2)*keys
        score = (self.u*overlap + self.v*overlap.abs()).sum(-1)/15.
        return q,score


class Head(nn.Module):
    def __init__(self, mode, seeds=DEFAULT, width=144):
        super().__init__()
        if mode not in MODES or not seeds or width<=0:
            raise ValueError('Invalid relay configuration')
        self.mode = mode
        self.seeds = tuple(seeds)
        self.width = 81 if mode=='direct' else width
        self.relay = Relay(mode,seeds,self.width)
        self.decision = MemoryDecision(seeds,self.width)

    def forward(self,a,keys,feedback=False):
        # [individual, independent query, cell] and [individual, query, item, cell].
        if (a.ndim!=3 or a.shape[0]!=len(self.seeds) or a.size(-1)!=81
                or keys.ndim!=4 or keys.shape[:2]!=a.shape[:2]
                or not keys.size(-2) or keys.size(-1)!=225):
            raise ValueError('Check individual, query, candidate and cell axes')
        if feedback and self.mode!='ternary':
            raise ValueError('Feedback requires the learnable ternary relay')
        b = self.relay(a)
        q,s = self.decision(b,keys)
        result = {}
        if feedback:
            # One local iteration. No access to a true label, another order, or
            # future answers. Re-use the transpose of the decoder's projection.
            # Internal sums are fp32, each transmitted snapshot is ternary.
            expectation = (s.softmax(-1).unsqueeze(-1)*keys).sum(-2)
            f = symbol(expectation-q)
            adjustment = .35*t.bmm(f,self.decision.w.mT)
            result.update(b0=b,q0=q,scores0=s,f=f)
            b = self.relay(a,adjustment)
            q,s = self.decision(b,keys)
        return dict(b=b,q=q,scores=s,**result)

    @t.no_grad()
    def choose(self,a,keys,feedback=False):
        """Forced-choice research API. Return -1 for ties, never execute."""
        r=self(a,keys,feedback=feedback)
        s=r['scores']
        best,ix=s.max(-1)
        tie=((best.unsqueeze(-1)-s)<=1e-6).sum(-1)>1
        return dict(choice=ix.masked_fill(tie,-1),**r)
