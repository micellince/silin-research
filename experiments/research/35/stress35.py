"""Repeat a bounded synthetic trajectory to exercise numerical restart safety.

Timing is optional and hardware-dependent. The equality and negative controls
are mandatory. More commits here do not mean more independent test questions.
"""
import argparse
from pathlib import Path
import tempfile
from time import perf_counter_ns

from corpus35 import np, t, json, save
from quick35 import read
from session35 import Session, BGE_ID
from session_test35 import blocked
from longhistory35 import ordered_replay
from sleep35 import center, replay
from continuing35 import Continuing


def milliseconds(start):
    return round((perf_counter_ns()-start)/1e6, 3)


def agrees(left, right):
    assert left.turn == right.turn and left._slept == right._slept
    assert left._events == right._events
    def state(s):
        n = s._subject
        return {**n.person._state(), **n.readouts}
    a, b = state(left), state(right)
    assert set(a) == set(b) and all(t.equal(a[k], b[k]) for k in a)


def trail(turn, fixture):
    if turn <= 92:
        return fixture['habit'][0, turn-1]
    return fixture['episodes'][(turn-93) % len(fixture['episodes'])]


def experiment(max_turn=3000):
    texts, cache, fixture = read()
    session = Session(cache.__getitem__, int(fixture['seed']),encoder_id=BGE_ID)
    ask = texts[int(fixture['ask'])]
    catalog = [texts[i] for i in fixture['catalog']]
    pre = session.prepare(catalog)
    points = (92, 252, 1000, 3000, 10000)
    rows = []
    nxt = None
    for turn in range(1, max_turn+1):
        q, a = trail(turn, fixture)
        session.finish(session.begin(texts[q]), texts[a])
        if nxt is not None:
            agrees(session, nxt)
            nxt = None
        if turn not in points:
            continue
        past = session._history()
        p = session._subject.person
        k, r = ordered_replay(p, past)
        diff = (center(k).T @ center(r) - p.relative.cov[0]).abs()
        failed = int((diff > (2e-5+2e-5*p.relative.cov[0].abs())).sum())
        try:
            replay(p, past)
            old_ok = True
        except ValueError:
            old_ok = False
        # The first state can be checked directly against the sealed procedure.
        if turn == 92:
            sealed = Continuing(p.seed)
            for x, y in past:
                sealed.commit(x, y)
            assert sealed.sleep(past)
        start = perf_counter_ns()
        split, cue = session.sleep()
        sleep_ms = milliseconds(start)
        if turn == 92:
            assert split and not cue
            assert set(session._subject.readouts) == set(sealed.readouts)
            assert all(t.equal(v, sealed.readouts[k]) for k,v in session._subject.readouts.items())
        with tempfile.TemporaryDirectory(prefix='silin35-life-') as tmp:
            root = Path(tmp)/'state'
            session.save(root)
            start = perf_counter_ns()
            other = Session.load(root, cache.__getitem__,encoder_id=BGE_ID)
            load_ms = milliseconds(start)
            agrees(session, other)
            external = other.prepare(catalog)
            # Same preview, both decoder paths, then a new realized turn.
            a0, b0 = session.begin(ask), other.begin(ask)
            assert all(t.equal(x,y) for x,y in zip(a0.signals,b0.signals))
            for mode in (False, True):
                a1 = session.recall(a0, pre, contextual=mode)
                b1 = other.recall(b0, external, contextual=mode)
                assert a1.contextual == b1.contextual
                assert all(t.equal(x,y) for x,y in zip(a1.result, b1.result))
            q1, y1 = trail(turn+1, fixture)
            other.finish(other.begin(texts[q1]), texts[y1])
            nxt = other
            # A valid length and stale or reordered observations must fail.
            bad = list(past)
            bad[0], bad[1] = bad[1], bad[0]
            if turn in (92, max_turn):
                blocked(lambda:ordered_replay(p, bad))
                blocked(lambda:ordered_replay(p, past[:-1]))
            row = dict(turn=turn, sealed_replay=old_ok, max_scatter_error=float(diff.max()),
                       mismatched_cells=failed, exact_restart=True, split=split, cue=cue,
                       sleep_ms=sleep_ms, load_ms=load_ms,
                       state_file=(root/'individual.npz').stat().st_size,
                       observation_file=(root/'observations.npz').stat().st_size)
            print(json.dumps(row), flush=True)
            rows.append(row)
        if turn == max_turn:
            session.finish(session.begin(texts[q1]), texts[y1])
            agrees(session, nxt)
    return dict(seed=int(fixture['seed']), initial=92, period=len(fixture['episodes']),
                samples=rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--turns', type=int, choices=(92,252,1000,3000,10000),default=3000)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--verify',action='store_true')
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O')
    data = experiment(args.turns)
    if args.verify:
        expected=json.loads((Path(__file__).parent/'results/lifetime_v2.json').read_text())
        assert len(data['samples']) == sum(i['turn']<=args.turns for i in expected['samples'])
        for now, ref in zip(data['samples'],expected['samples']):
            for key in ('turn','sealed_replay','mismatched_cells','max_scatter_error',
                        'exact_restart','split','cue'):
                assert now[key] == ref[key], (key, now, ref)
    if args.out:
        save(args.out,data)
