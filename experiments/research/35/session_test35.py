"""Real text at the API boundary, synthetic observations only."""
import argparse
import json
import tempfile
from pathlib import Path

from session35 import Session, BGE_ID, digest
from demo35 import encoder
from joint35 import material
from mixed35 import design, OPEN, cues
from corpus35 import ROOT, t, np, TARGET
from temporal35 import ContextShift


def examples():
    raw = {}
    words = {}
    for name in ('frozen','transfer_cues/cache','implicit_cues/cache','context/cues'):
        with np.load(ROOT/(name+'.npz')) as data:
            names = data['texts' if 'texts' in data else 'text'].tolist()
            words[name]=names
            for s,v in zip(names,data['raw']):
                raw[s]=t.tensor(v)
    return raw, words


def blocked(f):
    try: f()
    except (ValueError, TypeError, FileExistsError): return
    raise AssertionError('An invalid turn or file was accepted')


def equal(a,b,question,archive):
    assert a.turn==b.turn
    ta,tb=a.begin(question),b.begin(question)
    assert all(t.equal(i,j) for i,j in zip(ta.signals,tb.signals))
    for contextual in (True,False):
        x=a.recall(ta,archive,contextual=contextual)
        y=b.recall(tb,archive,contextual=contextual)
        assert x.contextual==y.contextual and all(t.equal(i,j) for i,j in zip(x.result,y.result))


def run(encoded, words, home):
    seed=71
    q=words['frozen']
    texts=q+words['transfer_cues/cache']+words['implicit_cues/cache']
    x=Session(encoded,seed,encoder_id=BGE_ID)
    other=Session(encoded,seed,encoder_id=BGE_ID)
    empty=home/'empty'
    x.save(empty)
    blocked(lambda:x.save(empty))
    blocked(lambda:Session.load(empty,encoded,encoder_id='other/512'))
    blocked(lambda:Session.load(empty,encoded))
    blocked(lambda:Session(encoded))
    blocked(lambda:Session(encoded,encoder_id=''))
    assert Session.load(empty,encoded,encoder_id=BGE_ID).turn==0
    a=x.begin(q[0])
    assert not x.recall(a,[]).contextual and x.recall(a,[]).result.choice.item()==-1
    blocked(lambda:other.finish(a,q[220]))
    blocked(lambda:x.finish(a,' '))
    blocked(lambda:x.begin(None))
    assert x.turn==0 and other.turn==0
    fixture, streams, held, _, _, _=material(seed,0)
    for j,(k,v) in enumerate(streams['interleaved'][0]):
        turn=x.begin(texts[k])
        assert turn.revision==j
        x.finish(turn,texts[v])
        if j==0:
            blocked(lambda:x.finish(a,q[220]))
            blocked(lambda:x.finish(turn,texts[v]))
    assert x.turn==92
    pool=x.prepare(q[220:])
    blocked(lambda:other.recall(other.begin(q[0]),pool))
    blocked(lambda:x.prepare(q[0]))
    start=x.begin(texts[held[6]])
    assert x.sleep()==(True,False)
    blocked(lambda:x.finish(start,q[221]))
    state=x.begin(texts[held[6]])
    assert all(t.equal(i,j) for i,j in zip(state.signals[:2],start.signals[:2]))
    assert not t.equal(start.signals.displacement,state.signals.displacement)
    old=x.recall(state,pool)
    new=x.recall(state,q[220:])
    assert all(t.equal(i,j) for i,j in zip(old.result,new.result))
    x.finish(state,q[222])
    x.save(home/'mixed')
    y=Session.load(home/'mixed',encoded,encoder_id=BGE_ID)
    blocked(lambda:y.recall(y.begin(q[0]),pool))
    y._project.center=y._project.center.clone()
    y._project.center[0]+=1
    assert x._projection_id()!=y._projection_id()
    y=Session.load(home/'mixed',encoded,encoder_id=BGE_ID)
    equal(x,y,texts[held[0]],q[220:])
    for obj in (x,y):
        obj.finish(obj.begin(q[0]),q[220])
    equal(x,y,texts[held[2]],q[220:])
    corpus=home/'mixed/observations.npz'
    # Only the temporary test archive is corrupted.
    with corpus.open('ab') as f: f.write(b'bad')
    blocked(lambda:Session.load(home/'mixed',encoded,encoder_id=BGE_ID))
    print('92 observed turns, rejected previews, sleep, restart and continued learning OK')

    # Now give a separate individual competing histories with repeated questions.
    menu=q+words['context/cues']
    x=Session(encoded,seed,encoder_id=BGE_ID)
    rows,conditional,truth,_=design(seed)
    for query,color,answer in rows[0]:
        x.finish(x.begin(menu[OPEN]),menu[int(cues(0,0)[color])])
        x.finish(x.begin(menu[query]),menu[220+answer])
    assert x.sleep()[1]
    i=int(np.flatnonzero(conditional[0].repeat(2))[0])
    query=menu[TARGET[i]]
    x.save(home/'context')
    for color in (0,1):
        net=Session.load(home/'context',encoded,encoder_id=BGE_ID)
        cue=menu[int(cues(0,0)[color])]
        net.finish(net.begin(menu[OPEN]),cue)
        pending=net.begin(query)
        assert not net.recall(pending,q[220:]).contextual
        check=net.recall(pending,q[220:],contextual=True)
        assert check.contextual
        top=int(check.result.scores[0].argmax())
        assert top==truth[0,0,color,i]
        print(cue,query,menu[220+top],'gate',int(check.result.choice[0]))
        net.save(home/f'context-{color}')
        loaded=Session.load(home/f'context-{color}',encoded,encoder_id=BGE_ID)
        equal(net,loaded,query,q[220:])
    # A broken completion marker must be rejected. Even fixing it cannot
    # silently move the independent time-cue boundary inside the event file.
    target=home/'context'
    m=target/'manifest.json'
    meta=json.loads(m.read_text())
    meta['slept']=8
    m.write_text(json.dumps(meta))
    blocked(lambda:Session.load(target,encoded,encoder_id=BGE_ID))
    (target/'manifest.sha256').write_text(digest(m))
    blocked(lambda:Session.load(target,encoded,encoder_id=BGE_ID))
    two=Session(encoded,seed,encoder_id=BGE_ID)
    for i in range(4):
        for c in (0,1):
            two.finish(two.begin(q[10+2*i+c]),menu[int(cues(0,0)[c])])
            two.finish(two.begin(q[i+5]),q[230+2*i+c])
    local,temporal=two.sleep()
    assert not local and temporal and two._fit_cue(8) is None
    print('Independent cue probe',local,temporal)
    old=home/'sixteen'
    two.save(old)
    recovered=Session.load(old,encoded,encoder_id=BGE_ID)
    assert recovered._cue_id()==two._cue_id()
    meta=json.loads((old/'manifest.json').read_text())
    meta['slept']=8
    (old/'manifest.json').write_text(json.dumps(meta))
    (old/'manifest.sha256').write_text(digest(old/'manifest.json'))
    blocked(lambda:Session.load(old,encoded,encoder_id=BGE_ID))
    # Repeated observations with no new outcome cannot create an exception.
    one=fixture[0].repeat(10,1)
    flat=net._subject.person.reply_codes(one)
    assert ContextShift.fit(one,flat) is None
    assert ContextShift.fit(one[:2],flat[:2]) is None


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--with-encoder',action='store_true')
    cli=parser.parse_args()
    raw,words=examples()
    convert=encoder() if cli.with_encoder else raw.__getitem__
    with tempfile.TemporaryDirectory(prefix='silin35-text-') as path:
        run(convert,words,Path(path))
