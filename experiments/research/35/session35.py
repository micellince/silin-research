"""Offline text-to-state research loop. No agent process, provider or live history.

Caller supplies an encoder (text -> single 512-dimensional CPU float tensor),
an actual answer at the end of a turn, and optional *external* memory records.
This in-process sample assumes a single writer. No recording to disk by default.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
from typing import NamedTuple

from longhistory35 import Replayable, ordered_replay
from individual35 import Snapshot, Match
from corpus35 import np, t
from demo35 import InputProjection
from temporal35 import ContextShift

BGE_ID='silin35/bge-zh-frozen-v1'


@dataclass(frozen=True)
class Turn:
    revision: int
    signals: Snapshot
    _token: object
    _question: bytes


class Recall(NamedTuple):
    result: Match
    contextual: bool


@dataclass(frozen=True)
class Catalog:
    """An optional caller-held table of reply codes, with no learned state."""
    _owner: object
    _codes: t.Tensor


def raw_trits(v):
    return v.to(t.int8).numpy().tobytes()


def trits(b):
    return t.from_numpy(np.frombuffer(b,dtype=np.int8).copy()).float()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Session:
    """A single path through the experiments, with opt-in context correction."""
    VERSION='silin35/text/v2'

    def __init__(self, encoder, seed=19, *, encoder_id):
        if not callable(encoder) or not isinstance(encoder_id,str) or not encoder_id.strip():
            raise ValueError('A text adapter and stable encoder identifier are required')
        self._subject=Replayable(seed)
        self._project=InputProjection(seed)
        self._encoder=encoder
        # A custom adapter must specify its own stable version. The frozen
        # adapter checks the two model files before serving any real text.
        self._encoder_id=encoder_id
        self._owner=object()
        self._token=object()
        self._events=[]
        self._slept=0
        self._temporal=None

    @property
    def turn(self):
        return self._subject.turn

    def _sense(self,text):
        if not isinstance(text,str) or not text.strip():
            raise ValueError('A nonempty natural-language utterance is required')
        v=self._encoder(text)
        if (not isinstance(v,t.Tensor) or tuple(v.shape)!=(512,) or v.device.type!='cpu'
                or v.dtype!=t.float32 or not t.isfinite(v).all() or not v.norm()>0):
            raise ValueError('Expected one finite, nonzero 512-dimensional float32 vector')
        return self._project(v.detach())

    def begin(self,question):
        # Several hypothetical questions may be read from the same moment.
        # Only the first actual observation is allowed to advance that moment.
        x=self._sense(question)
        return Turn(self.turn,self._subject.forecast(x),self._token,raw_trits(x))

    def _check(self,pending):
        if (not isinstance(pending,Turn) or pending._token is not self._token or
                pending.revision!=self.turn):
            raise ValueError('Different subject or stale preview')

    def finish(self,pending,observed):
        self._check(pending)
        y=self._sense(observed)
        info=self._subject.commit(trits(pending._question),y)
        self._events.append((pending._question,raw_trits(y)))
        self._token=object()
        return float(info['surprise'].item())

    def prepare(self,records):
        """Encode external records once. Valid for this live session only."""
        if isinstance(records,(str,bytes,Catalog)):
            raise TypeError('Provide a collection of candidate replies, not one string')
        p=self._subject.person
        # Use the same one-row path as finish() even at a threshold tie.
        rows=[p.reply_codes(self._sense(s)) for s in records]
        return Catalog(self._owner,t.cat(rows) if rows else t.empty(0,256))

    def recall(self,pending,records,*,contextual=False):
        """Return a ranking and abstention indicator. No candidate enters learning."""
        self._check(pending)
        archive=records if isinstance(records,Catalog) else self.prepare(records)
        if archive._owner is not self._owner:
            raise ValueError('Catalog belongs to a different live session')
        catalog=archive._codes
        p=self._subject.person
        used=False
        b=pending.signals.contribution
        if contextual and self._temporal:
            recent=[p.reply_codes(trits(y))[0] for x,y in self._events[-2:]]
            used=bool(self._temporal.cue(recent))
            x=trits(pending._question)[None]
            prior=p.net.predict(x[None])
            b=self._temporal.contribution(p,prior,x,recent)
        return Recall(p.match(b,catalog),used)

    def _history(self):
        return [(trits(a),trits(b)) for a,b in self._events]

    def _fit_cue(self,n):
        if not n: return None
        q,r=zip(*self._events[:n])
        x=t.stack([trits(item) for item in q])
        y=t.stack([trits(item) for item in r])
        # Single-row encoding is deliberate at the threshold boundary.
        replies=t.cat([self._subject.person.reply_codes(v) for v in y])
        return ContextShift.fit(x,replies)

    def sleep(self):
        """An explicit offline step. No raw text, execution or wall clock."""
        if not self.turn: return False,False
        cue=self._fit_cue(self.turn)
        local=self._subject.sleep(self._history())
        self._temporal=cue
        self._slept=self.turn
        self._token=object()
        return local,cue is not None

    def save(self,folder):
        """New folder only. Encoded observations are sensitive, not anonymous."""
        root=Path(folder)
        root.mkdir(exist_ok=False)
        person=root/'individual.npz'
        log=root/'observations.npz'
        self._subject.save(person)
        rows=np.frombuffer(b''.join(a+b for a,b in self._events),dtype='i1').reshape(-1,2,1024)
        with log.open('xb') as f:
            # The temporal head can exist even when the local C split is off.
            # Bind its exact learning boundary and digest to the observation log.
            np.savez_compressed(f,events=rows,slept=self._slept,cue=self._cue_id())
        m=dict(version=self.VERSION,turn=self.turn,slept=self._slept,encoder=self._encoder_id,
               projection=self._projection_id(),
               state=digest(person),log=digest(log))
        manifest=root/'manifest.json'
        manifest.write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
        # Last file acts as a completion marker, not as authentication.
        (root/'manifest.sha256').write_text(digest(manifest)+'\n',encoding='ascii')

    def _cue_id(self):
        if self._temporal is None: return 'absent'
        c=self._temporal
        h=hashlib.sha256(json.dumps([c.origin,c.half,c.lag]).encode())
        for v in (c.axis,c.weights):
            h.update(v.contiguous().numpy().tobytes())
        return h.hexdigest()

    def _projection_id(self):
        h=hashlib.sha256()
        for x in (self._project.center,self._project.map):
            h.update(x.contiguous().numpy().tobytes())
        return h.hexdigest()

    @classmethod
    def load(cls,folder,encoder,*,encoder_id):
        root=Path(folder)
        manifest=root/'manifest.json'
        seal=root/'manifest.sha256'
        if not seal.is_file() or not manifest.is_file() or seal.read_text().strip()!=digest(manifest):
            raise ValueError('Missing or inconsistent manifest')
        meta=json.loads(manifest.read_text(encoding='utf-8'))
        person,log=root/'individual.npz',root/'observations.npz'
        if (meta['version']!=cls.VERSION or meta['encoder']!=encoder_id
                or digest(person)!=meta['state'] or digest(log)!=meta['log']):
            raise ValueError('Checkpoint files do not match')
        net=Replayable.load(person)
        step=meta['slept']
        if (meta['turn']!=net.turn or type(step)!=int or not 0<=step<=net.turn
                or (net.active and net.prepared!=step)):
            raise ValueError('Inconsistent observation boundary')
        with np.load(log,allow_pickle=False) as f:
            if f['slept'].item()!=step:
                raise ValueError('Inconsistent sleep boundary')
            cue=f['cue'].item()
            rows=f['events']
            if (rows.shape!=(net.turn,2,1024) or rows.dtype!=np.int8 or
                    not np.isin(rows,(-1,0,1)).all()):
                raise ValueError('Invalid trajectory')
        s=cls(encoder,net.person.seed,encoder_id=encoder_id)
        if s._projection_id()!=meta['projection']:
            raise ValueError('Input projection has changed')
        s._subject=net
        s._events=[(x.tobytes(),y.tobytes()) for x,y in rows]
        if net.turn: ordered_replay(net.person,s._history())
        s._slept=step
        s._temporal=s._fit_cue(step)
        if s._cue_id()!=cue:
            raise ValueError('Inconsistent temporal readout')
        return s
