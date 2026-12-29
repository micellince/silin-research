"""A context-dependent residual for an optional Memory readout.

Only sleep sees the complete observed trajectory. At query time the additional
readout has one weight matrix, a cue axis and up to two observed reply codes.
It never modifies the person's A/B/C or authorizes any external operation.
"""
from dataclasses import dataclass
from corpus35 import t
from network35 import normalize
from overlap35 import DEFAULT_RIDGE


@dataclass(frozen=True)
class ContextShift:
    axis: t.Tensor
    origin: float
    half: float
    lag: int
    weights: t.Tensor

    @classmethod
    @t.no_grad()
    def fit(cls, questions, replies):
        """Return None when there is insufficient evidence for a common cue.

        Each repeated key gets at most one vote per lag. Grouping is internal
        by exact trit equality. That assumption is checked by paraphrase tests.
        """
        for matrix, columns in ((questions,1024),(replies,256)):
            if (matrix.shape != (len(questions),columns) or matrix.device.type != 'cpu'
                    or matrix.dtype != t.float32 or not (matrix.abs().eq(1)|matrix.eq(0)).all()):
                raise ValueError('Expected observed CPU ternary rows')
        # Equality on bytes is appropriate here: values are converted to int8
        # to eliminate signed zero. No record ID survives construction.
        where = {}
        for i, row in enumerate(questions.to(t.int8).numpy()):
            where.setdefault(row.tobytes(),[]).append(i)
        pairs = [(i,ix[-2],ix[-1]) for i,ix in enumerate(where.values())
                 if len(ix)>=2 and not t.equal(replies[ix[-2]],replies[ix[-1]])]
        if len(pairs)<4: return None
        best = None
        for lag in (1,2):
            candidates = [v for v in pairs if v[1]>=lag]
            if len(candidates)<4: continue
            columns, left, right = t.tensor(candidates).T
            prev, later = replies[left-lag], replies[right-lag]
            delta = normalize((later-prev).double())
            if int(delta.norm(dim=-1).gt(0).sum())<4: continue
            # A zero difference counts as a miss, not as proof of consistency.
            values, vectors = t.linalg.eigh(delta.T @ delta)
            mass = float(values[-1])/len(candidates)
            if mass <= .5 or (best and mass<=best[0]): continue
            axis = vectors[:,-1].float()
            a, b = prev@axis, later@axis
            origin = float(t.median((a+b)/2))
            half = float(t.median((a-b).abs()/2))
            if half<1.e-6: continue
            selected = (a-b).abs()>=half
            if int(selected.sum())<4: continue
            slope = (replies[right]-replies[left]) * (.5*t.sign(b-a))[:,None]
            target = t.zeros(len(where),256)
            target[columns[selected]]=slope[selected]
            best=(mass, axis, origin, half, lag, target)
        if best is None: return None
        _, axis, origin, half, lag, target = best
        # Solve in the smaller space. No table of source questions is needed later.
        x = normalize(questions[[v[-1] for v in where.values()]])
        reg = DEFAULT_RIDGE
        if len(x) <= x.shape[1]:
            weights = x.T @ t.linalg.solve(x@x.T + reg*t.eye(len(x)),target)
        else:
            weights = t.linalg.solve(x.T@x+reg*t.eye(x.shape[1]),x.T@target)
        return cls(axis,origin,half,lag,weights)

    def cue(self, recent, *, fixed=False):
        """Most recent qualifying observation in chronological buffer order."""
        for distance in ((self.lag,) if fixed else (1,2)):
            if distance>len(recent): continue
            d = float(recent[-distance]@self.axis)-self.origin
            if abs(d)>=self.half*.5:
                return 1 if d>0 else -1
        return 0

    @t.no_grad()
    def contribution(self, person, forecast, questions, recent, *, fixed=False):
        # Both the baseline and the modified signal are quantized with the
        # same code. Only an optional read operation is changed.
        sign = self.cue(recent, fixed=fixed)
        drive = forecast.drive[0]
        if sign:
            drive = drive + sign*(normalize(questions)@self.weights)
        return person.net.c.code(drive)
