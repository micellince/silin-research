"""One new, trusted experiment directory per person. No automatic ingestion.

A unique, completed question/reply or an effective new correction advances the
clock once. On a boundary the experience is learned at the old width FIRST.
New cells start with no past state. Explicit records stay at their native width.
By default only the decoder keeps growing once the shared 9x9 stage is reached.
"""
from growth import GrowNet, encode, grow, pad, matrix, learn_one, load30, SEEDS, t, tri, unit
from lab import Encoder
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import sqlite3

BIRTH = Path(__file__).resolve().parent.parent / '30' / 'results'
DB = 'memory31.sqlite3'
START = 6
MODES = ('decoder-only', 'joint')
COURSES = ('mixed_birth', 'birth')


def pack(state):
    buf = io.BytesIO()
    t.save(state, buf)
    return buf.getvalue()


def sizes(s):
    steps = (s['turns'] + s['lessons']) // s['grow_every']
    decoder = min(s['max_side'], START + 3*steps)
    return (min(9, decoder) if s['mode'] == 'decoder-only' else decoder), decoder


def progress(s):
    samples = s['turns'] + s['lessons']
    left = s['grow_every'] - samples % s['grow_every']
    d = s['decoder_side']
    return dict(mode=s['mode'], samples=samples, side=s['side'], nodes=s['side']**2,
                decoder_side=d, decoder_nodes=d**2, growths=(d-START)//3,
                until_growth=left if d < s['max_side'] else None)


@t.no_grad()
def initialize(home, seed=19, course='mixed_birth', min_similarity=.55,
               grow_every=16, max_side=18, mode='decoder-only'):
    if seed not in SEEDS or course not in COURSES or not 0 <= min_similarity <= 1:
        raise ValueError('Invalid seed, curriculum or cutoff')
    if type(grow_every) is not int or grow_every < 1:
        raise ValueError('grow_every must be a positive integer')
    if mode not in MODES:
        raise ValueError('Expected decoder-only or joint')
    if type(max_side) is not int or max_side not in range(9, 37, 3):
        raise ValueError('max_side must be a multiple of 3 from 9 to 36')
    birth = load30(BIRTH / (course+'.pt'))
    net = GrowNet([seed], side=START)
    net.load_state_dict(birth.subset([birth.seeds.index(seed)]).state_dict())
    axes = t.load(BIRTH/'projection.pt', weights_only=True, map_location='cpu')
    state = dict(seed=seed, course=course, cutoff=min_similarity, axes=axes,
                 weights=net.state_dict(), h=net.blank().to(t.int8), side=START,
                 decoder_side=START, mode=mode, turns=0, lessons=0,
                 grow_every=grow_every, max_side=max_side,
                 salt=os.urandom(16))
    home = Path(home)
    home.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = home / DB
    con = sqlite3.connect(path)
    try:
        os.chmod(path, 0o600)
        with con:
            con.execute('BEGIN IMMEDIATE')
            con.execute('CREATE TABLE person(id INTEGER PRIMARY KEY CHECK(id=1), state BLOB NOT NULL)')
            con.execute('''CREATE TABLE records(id INTEGER PRIMARY KEY AUTOINCREMENT,
                         turn INTEGER NOT NULL UNIQUE, text TEXT NOT NULL, side INTEGER NOT NULL,
                         code BLOB NOT NULL CHECK(length(code)=side*side))''')
            # Store a per-person fingerprint, never the raw reply or teaching query.
            con.execute('''CREATE TABLE samples(key BLOB PRIMARY KEY, turn INTEGER NOT NULL,
                         ref INTEGER REFERENCES records(id)) WITHOUT ROWID''')
            con.execute('INSERT INTO person VALUES(1,?)', (pack(state),))
    finally:
        con.close()


def fingerprint(s, *parts):
    data = json.dumps(parts, ensure_ascii=False, separators=(',', ':')).encode()
    return hashlib.sha256(s['salt'] + data).digest()


def record_code(side, blob, current):
    if not START <= side <= current or side % 3 or len(blob) != side**2:
        raise ValueError('Invalid historical width')
    x = t.frombuffer(bytearray(blob), dtype=t.int8).float()
    if not t.equal(x, tri(x)):
        raise ValueError('Invalid record symbols')
    return x


class PersonalMemory:
    def __init__(self, home, encoder=None):
        path = (Path(home)/DB).resolve(strict=True)
        self.conn = sqlite3.connect(path.as_uri()+'?mode=rw', uri=True, timeout=10)
        self.conn.execute('PRAGMA foreign_keys=ON')
        self.encoder = encoder

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.conn.close()

    def _read(self, writing=False):
        self.conn.execute('BEGIN IMMEDIATE' if writing else 'BEGIN')
        raw = self.conn.execute('SELECT state FROM person WHERE id=1').fetchone()[0]
        s = t.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
        if s['mode'] not in MODES or (s['side'], s['decoder_side']) != sizes(s):
            raise ValueError('Invalid growth clock')
        net = GrowNet([s['seed']], side=s['side'], decoder_side=s['decoder_side'])
        net.load_state_dict(s['weights'])
        h = s['h'].float()
        if h.shape != (1, 1, net.n) or not t.equal(h, tri(h)):
            raise ValueError('Invalid persistent state')
        return s, net.eval(), h

    def _finish(self, s, net, h, key, ref):
        # Same transaction as the duplicate check, training and optional record.
        self.conn.execute('INSERT INTO samples VALUES(?,?,?)', (key, s['turns'], ref))
        side, decoder = sizes(s)
        grew = decoder > net.decoder_side
        if grew:
            net = grow(net, side, decoder)
            if side > s['side']:
                h = pad(h, side)
        if h.shape != (1, 1, net.n) or not t.equal(h, tri(h)):
            raise ValueError('Invalid new state')
        if not all(t.isfinite(p).all() for p in net.parameters()):
            raise FloatingPointError('Invalid weights')
        s.update(side=net.side, decoder_side=net.decoder_side,
                 weights=net.state_dict(), h=h.detach().to(t.int8))
        self.conn.execute('UPDATE person SET state=? WHERE id=1', (pack(s),))
        return dict(learned=True, grew=grew, ref=ref, **progress(s))

    def _input(self, s, text, record=False):
        if not text.strip():
            raise ValueError('An empty message cannot be encoded')
        if self.encoder is None:
            self.encoder = Encoder()
        raw = self.encoder(text.strip())
        if raw.shape != (512,) or not t.isfinite(raw).all():
            raise ValueError('Invalid text vector')
        side = s['decoder_side'] if record else s['side']
        return encode(raw, s['axes'], side).view(1, 1, side**2)

    def status(self):
        with self.conn:
            s, _, h = self._read()
            count = self.conn.execute('SELECT count(*) FROM records').fetchone()[0]
            return {**{k:s[k] for k in ('turns','lessons','course','seed','cutoff','grow_every','max_side')},
                    **progress(s), 'records':count, 'active_cells':int(h.count_nonzero())}

    def commit(self, question, reply, remember=False):
        if not question.strip() or not reply.strip():
            raise ValueError('A completed question and reply are required')
        with self.conn:
            s, net, h = self._read(True)
            key = fingerprint(s, 'commit', question.strip(), reply.strip())
            old = self.conn.execute('SELECT turn,ref FROM samples WHERE key=?', (key,)).fetchone()
            if old:
                return dict(learned=False, reason='duplicate', grew=False, turn=old[0],
                            ref=old[1], prediction_loss=None, **progress(s))
            # encode preserves every previous coordinate. The extra record
            # symbols never enter the smaller online network or its teacher.
            symbols = self._input(s, question, record=remember)
            x, y = symbols[..., :net.n], self._input(s, reply)
            if not x.any() or not y.any():
                raise ValueError('No usable signal')
            h, loss = learn_one(net, h, x, y)
            s['turns'] += 1
            ref = None
            if remember:
                ref = self.conn.execute('INSERT INTO records(turn,text,side,code) VALUES(?,?,?,?)',
                    (s['turns'], question, net.decoder_side, symbols.to(t.int8).numpy().tobytes())).lastrowid
            return dict(turn=s['turns'], prediction_loss=loss.item(),
                        **self._finish(s, net, h, key, ref))

    @t.no_grad()
    def recall(self, question, trace=False):
        with self.conn:
            s, net, h = self._read()
            x = self._input(s, question)
            z, p, code = net.query(h, x)
            # No padding or re-encoding. Normalize AFTER slicing both sides to
            # the old width. The query prefix has its own norm at each width.
            prefixes = {}
            candidates = []
            for ref, side, blob in self.conn.execute('SELECT id,side,code FROM records ORDER BY id'):
                target = record_code(side, blob, net.decoder_side)
                if side not in prefixes:
                    prefixes[side] = unit(code[0, 0, :side**2])
                score = float(t.dot(prefixes[side], unit(target)))
                candidates.append(dict(ref=ref, side=side, score=score))
            candidates = sorted(candidates, key=lambda r:-r['score'])[:3]
            ref = None
            if candidates and candidates[0]['score'] >= s['cutoff'] and (
                    len(candidates) == 1 or candidates[0]['score']-candidates[1]['score'] > 1e-6):
                ref = candidates[0]['ref']
            out = dict(ref=ref, abstain=ref is None, executable=False)
            if trace:
                out.update(side=net.side, decoder_side=net.decoder_side, candidates=candidates)
                out['maps'] = {k:matrix(v[0, 0], net.side).to(t.int8).tolist()
                               for k,v in zip(('input','previous','current','predicted'), (x,h,z,p))}
                out['maps']['memory'] = matrix(code[0, 0], net.decoder_side).to(t.int8).tolist()
            return out

    def source(self, ref):
        row = self.conn.execute('SELECT turn,text,side FROM records WHERE id=?', (ref,)).fetchone()
        if row is None:
            raise ValueError('No such personal record')
        return dict(ref=ref, turn=row[0], text=row[1], side=row[2])

    @t.no_grad()
    def teach(self, question, ref):
        if type(ref) is not int:
            raise ValueError('Expected an integer record number')
        with self.conn:
            s, net, h = self._read(True)
            row = self.conn.execute('SELECT side,code FROM records WHERE id=?', (ref,)).fetchone()
            if row is None:
                raise ValueError('No such personal record')
            key = fingerprint(s, 'teach', question.strip(), ref)
            skipped = dict(learned=False, grew=False, lessons=s['lessons'], ref=ref, **progress(s))
            if self.conn.execute('SELECT 1 FROM samples WHERE key=?', (key,)).fetchone():
                return dict(reason='duplicate', **skipped)
            target = record_code(*row, net.decoder_side).view(1, 1, -1)
            _, pred, code = net.query(h, self._input(s, question))
            if not target.any() or not pred.any():
                raise ValueError('No usable signal')
            n = target.size(-1)
            if t.equal(code[..., :n], target):
                return dict(reason='already_correct', **skipped)
            # All current predicted cells may contribute. Only columns with
            # an observed target are supervised. Unborn cells have no label.
            w = net.memory.w[..., :n]
            residual = target - t.bmm(pred, w)
            w.add_(t.bmm(pred.mT, residual) / pred.square().sum())
            if not t.equal(net.memory(pred)[..., :n], target):
                raise FloatingPointError('Correction failed')
            s['lessons'] += 1
            return dict(lessons=s['lessons'], **self._finish(s, net, h, key, ref))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('home', type=Path)
    sub = p.add_subparsers(dest='cmd', required=True)
    init = sub.add_parser('init')
    init.add_argument('--seed', type=int, default=19, choices=SEEDS)
    init.add_argument('--course', default='mixed_birth', choices=COURSES)
    init.add_argument('--cutoff', type=float, default=.55)
    init.add_argument('--grow-every', type=int, default=16)
    init.add_argument('--max-side', type=int, default=18, choices=range(9, 37, 3))
    init.add_argument('--mode', choices=MODES, default='decoder-only')
    sub.add_parser('status')
    add = sub.add_parser('commit')
    add.add_argument('question')
    add.add_argument('reply')
    add.add_argument('--remember', action='store_true')
    ask = sub.add_parser('recall')
    ask.add_argument('question')
    ask.add_argument('--trace', action='store_true')
    sub.add_parser('open').add_argument('ref', type=int)
    teach = sub.add_parser('teach')
    teach.add_argument('question')
    teach.add_argument('ref', type=int)
    args = p.parse_args()
    if args.cmd == 'init':
        initialize(args.home, args.seed, args.course, args.cutoff, args.grow_every, args.max_side, args.mode)
    with PersonalMemory(args.home) as m:
        if args.cmd in ('init', 'status'):
            result = m.status()
        elif args.cmd == 'commit':
            result = m.commit(args.question, args.reply, args.remember)
        elif args.cmd == 'recall':
            result = m.recall(args.question, args.trace)
        elif args.cmd == 'open':
            result = m.source(args.ref)
        else:
            result = m.teach(args.question, args.ref)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
