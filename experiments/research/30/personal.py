"""A standalone local Memory service for a single experiment directory.

One directory, one private state database. Does not read or alter an existing
Silin Home. No RPC, no installation and no implicit ingestion. Only explicitly
retained records have source text. A recall never writes or starts a new turn.
"""
from model import (ROOT, OUT, N, SEEDS, SIDE, Silin, load, t, unit, tri,
                   learn_one, distances)
from lab import Encoder, Data, digest
from pathlib import Path
import io
import sqlite3
import os
import argparse
import json

PROJECTION=OUT/'projection.pt'


def export_axes():
    d=Data()
    t.save(dict(center=d.mu.clone(),basis=d.proj.clone()),PROJECTION)


def initialize(home,seed=19,course='mixed_birth',min_similarity=.55):
    home=Path(home)
    if seed not in SEEDS or course not in ('mixed_birth','birth'):
        raise ValueError('Invalid seed or curriculum')
    if not 0<=min_similarity<=1:
        raise ValueError('Invalid minimum similarity')
    net=load(OUT/(course+'.pt')).subset([SEEDS.index(seed)])
    axes=t.load(PROJECTION,map_location='cpu',weights_only=True)
    home.mkdir(mode=0o700,parents=True,exist_ok=False)
    db=home/'memory30.sqlite3'
    con=sqlite3.connect(db)
    os.chmod(db,0o600)
    try:
        with con:
            con.execute('CREATE TABLE person (id INTEGER PRIMARY KEY CHECK(id=1), state BLOB NOT NULL)')
            con.execute('CREATE TABLE records (id INTEGER PRIMARY KEY AUTOINCREMENT, turn INTEGER, text TEXT, code BLOB)')
            state=dict(seed=seed,course=course,axes=axes,turns=0,lessons=0,
                       cutoff=min_similarity,weights=net.state_dict(),h=net.blank().to(t.int8))
            con.execute('INSERT INTO person VALUES (1,?)',(encode_state(state),))
    finally:
        con.close()


def encode_state(state):
    buf=io.BytesIO()
    t.save(state,buf)
    return buf.getvalue()


class PersonalMemory:
    """Local trusted files only. All learning or writes are explicit."""
    def __init__(self,home,encoder=None):
        path=(Path(home)/'memory30.sqlite3').resolve(strict=True)
        self.conn=sqlite3.connect(path.as_uri()+'?mode=rw',uri=True,timeout=10)
        self.encoder=encoder

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.conn.close()

    def _read(self,writing=False):
        self.conn.execute('BEGIN IMMEDIATE' if writing else 'BEGIN')
        raw=self.conn.execute('SELECT state FROM person WHERE id=1').fetchone()[0]
        s=t.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        net=Silin([s['seed']])
        net.load_state_dict(s['weights'])
        h=s['h'].float()
        if h.shape!=(1,1,N) or not t.equal(h,tri(h)):
            raise ValueError('Invalid persistent state')
        return s,net.eval(),h

    def _write(self,s,net,h):
        assert t.equal(h,tri(h)) and all(t.isfinite(p).all() for p in net.parameters())
        s.update(weights=net.state_dict(),h=h.detach().to(t.int8))
        self.conn.execute('UPDATE person SET state=? WHERE id=1',(encode_state(s),))

    def _input(self,s,text):
        if not text.strip():
            raise ValueError('An empty message cannot be encoded')
        if self.encoder is None:
            self.encoder=Encoder()
        raw=self.encoder(text)
        a=s['axes']
        return tri(SIDE*unit((raw-a['center'])@a['basis'])).view(1,1,N)

    def status(self):
        with self.conn:
            s,net,h=self._read()
            count=self.conn.execute('SELECT count(*) FROM records').fetchone()[0]
            return {**{k:s[k] for k in ('turns','lessons','course','seed','cutoff')},
                    'records':count,'active_cells':int(h.count_nonzero())}

    def commit(self,question,reply,remember=False):
        # The caller submits a completed experience. A raw reply is never
        # stored. A record is a pointer to one explicitly retained statement.
        with self.conn:
            s,net,h=self._read(True)
            x=self._input(s,question)
            y=self._input(s,reply)
            h,loss=learn_one(net,h,x,y)
            s['turns']+=1
            ref=None
            if remember:
                ref=self.conn.execute('INSERT INTO records(turn,text,code) VALUES (?,?,?)',
                        (s['turns'],question,x.to(t.int8).numpy().tobytes())).lastrowid
            self._write(s,net,h)
            return dict(turn=s['turns'],ref=ref,prediction_loss=loss.item())

    @t.no_grad()
    def recall(self,question,trace=False):
        with self.conn:
            s,net,h=self._read()
            x=self._input(s,question)
            z,p,code=net.query(h,x)
            # No post-hoc lexical fallback, source IDs or timestamps added.
            rows=self.conn.execute('SELECT id,code FROM records ORDER BY id').fetchall()
            candidates=[]
            if rows:
                bank=t.frombuffer(bytearray(b''.join(r[1] for r in rows)),dtype=t.int8).view(-1,N).float()
                sim=distances(code[0],bank)[0]
                candidates=[dict(ref=rows[j][0],score=float(sim[j]))
                            for j in t.argsort(sim,descending=True,stable=True)[:3].tolist()]
            ref=None
            if candidates and candidates[0]['score']>=s['cutoff'] and (
                    len(candidates)==1 or candidates[0]['score']-candidates[1]['score']>1e-6):
                ref=candidates[0]['ref']
            out=dict(ref=ref,abstain=ref is None,executable=False)
            if trace:
                out['candidates']=candidates
                out['maps']={k:v.to(t.int8).reshape(SIDE,SIDE).tolist() for k,v in
                             zip(('input','previous','current','predicted','memory'),(x,h,z,p,code))}
            return out

    def source(self,ref):
        row=self.conn.execute('SELECT turn,text FROM records WHERE id=?',(ref,)).fetchone()
        if row is None:
            raise ValueError('No such personal record')
        return dict(ref=ref,turn=row[0],text=row[1])

    def teach(self,question,ref):
        # Supervised correction is separate from the teacher's future-state
        # learning. A single delta step modifies only the private Memory matrix.
        with self.conn,t.no_grad():
            s,net,h=self._read(True)
            row=self.conn.execute('SELECT code FROM records WHERE id=?',(ref,)).fetchone()
            if row is None:
                raise ValueError('No such personal record')
            target=t.frombuffer(bytearray(row[0]),dtype=t.int8).view(1,1,N).float()
            _,pred,_=net.query(h,self._input(s,question))
            if not target.any() or not pred.any():
                raise ValueError('No usable signal')
            w=net.memory.w
            residual=target-t.bmm(pred,w)
            w.add_(t.bmm(pred.mT,residual)/pred.square().sum())
            s['lessons']+=1
            self._write(s,net,h)
            return dict(lessons=s['lessons'],ref=ref)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    sub=p.add_subparsers(dest='cmd',required=True)
    init=sub.add_parser('init')
    init.add_argument('--seed',type=int,default=19,choices=SEEDS)
    init.add_argument('--course',default='mixed_birth',choices=['mixed_birth','birth'])
    init.add_argument('--cutoff',type=float,default=.55)
    sub.add_parser('status')
    add=sub.add_parser('commit')
    add.add_argument('question')
    add.add_argument('reply')
    add.add_argument('--remember',action='store_true')
    ask=sub.add_parser('recall')
    ask.add_argument('question')
    ask.add_argument('--trace',action='store_true')
    sub.add_parser('open').add_argument('ref',type=int)
    teach=sub.add_parser('teach')
    teach.add_argument('question')
    teach.add_argument('ref',type=int)
    args=p.parse_args()
    if args.cmd=='init':
        initialize(args.home,args.seed,args.course,args.cutoff)
    with PersonalMemory(args.home) as m:
        if args.cmd in ('init','status'):
            out=m.status()
        elif args.cmd=='commit':
            out=m.commit(args.question,args.reply,args.remember)
        elif args.cmd=='recall':
            out=m.recall(args.question,args.trace)
        elif args.cmd=='open':
            out=m.source(args.ref)
        else:
            out=m.teach(args.question,args.ref)
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
