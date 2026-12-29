"""Offline storage tests. Only the seven synthetic texts in 30/smoke.npz
are encoded, recombined to exercise storage boundaries, not to measure recall.
Every database, including the subprocess tests, lives in a temporary directory.
"""
import personal31 as p
from growth import t, layout, encode
from lab import np, digest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import itertools
import json
import subprocess
import sys
import unittest

with np.load(p.BIRTH.parent/'smoke.npz') as f:
    VECTORS = dict(zip(f['strings'].tolist(), t.from_numpy(f['emb'])))
QUERY, FIRST, OK, SECOND, ACK, RAIN, WET = VECTORS


def memory(path):
    return p.PersonalMemory(path, VECTORS.__getitem__)


def child(path, *args):
    # A fresh interpreter runs the real CLI with only the local encoder replaced.
    program = ('import personal31 as p; from test_personal31 import VECTORS; '
               'p.Encoder=lambda:VECTORS.__getitem__; p.main()')
    out = subprocess.check_output([sys.executable, '-B', '-c', program, str(path), *args],
                                  cwd=Path(__file__).resolve().parent)
    return json.loads(out)


def snapshot(m):
    with m.conn:
        state, _, _ = m._read()
    return state


def rows(m):
    return m.conn.execute('SELECT id,turn,text,side,code FROM records ORDER BY id').fetchall()


class PersonalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = Path(tmp.name)/'alpha', Path(tmp.name)/'beta'

    def test_defaults(self):
        # 42 distinct ordered pairs followed by genuinely different corrections.
        # The first five record widths are measured before the growth transaction.
        for mode in p.MODES:
            path = self.a if mode == 'decoder-only' else self.b
            p.initialize(path, **({} if mode == 'decoder-only' else {'mode':mode}))
            with memory(path) as m:
                self.assertEqual(m.status()['mode'], mode)
                self.assertEqual(m.status()['grow_every'], 16)
                self.assertEqual(m.status()['max_side'], 18)
                events = []
                names = list(VECTORS)
                for offset in range(1, 7):
                    for i, q in enumerate(names):
                        events.append(m.commit(q, names[(i+offset)%7], len(events) in (0,1,2,16,32)))
                for q, ref in itertools.product(names, range(1, 6)):
                    result = m.teach(q, ref)
                    if result['learned']:
                        events.append(result)
                    if len(events) == 65:
                        break
                self.assertEqual(len(events), 65)
                self.assertEqual([x['samples'] for x in events if x['grew']], [16,32,48,64])
                for i, item in enumerate(events, 1):
                    d = 6 + 3*(i//16)
                    self.assertEqual(item['decoder_side'], d)
                    self.assertEqual(item['side'], d if mode=='joint' else min(9,d))
                self.assertIsNone(m.status()['until_growth'])
                self.assertEqual([r[3] for r in rows(m)], [6,6,6,9,12])
                self.assertEqual(m.status()['samples'], 65)
                self.assertEqual(m.conn.execute('SELECT count(*) FROM samples').fetchone()[0], 65)

    def test_growth_and_native_widths(self):
        for mode, path in zip(p.MODES, (self.a, self.b)):
            p.initialize(path, mode=mode, grow_every=2)
            saved = []
            pairs = [(FIRST, OK), (SECOND, ACK), (RAIN, WET), (QUERY, FIRST),
                     (OK, FIRST), (ACK, SECOND), (WET, RAIN)]
            for i, pair in enumerate(pairs):
                # Reopen for each transaction, including the first step after growth.
                with memory(path) as m:
                    self.assertEqual(rows(m), saved)
                    result = m.commit(*pair, remember=i%2 == 0)
                    self.assertEqual(result['grew'], i%2 == 1)
                    if result['ref']:
                        row = rows(m)[-1]
                        ref, turn, q, side, blob = row
                        self.assertEqual((ref, turn, q, side), (i//2+1, i+1, pair[0], 6+3*(i//2)))
                        expected = encode(VECTORS[q], snapshot(m)['axes'], side)
                        self.assertEqual(blob, expected.to(t.int8).numpy().tobytes())
                        saved.append(row)
            with memory(path) as m:
                old = snapshot(m)
                self.assertTrue(m.teach(QUERY, 1)['grew'])
                self.assertEqual(m.recall(QUERY)['ref'], 1)
                self.assertEqual(rows(m), saved)
                self.assertEqual(m.source(1)['text'], FIRST)
                self.assertEqual(m.source(4)['side'], 15)
                before = snapshot(m)
                n = 81 if mode=='decoder-only' else 324
                w = before['weights']['memory.w']
                self.assertEqual(tuple(w.shape), (1,n,324))
                self.assertTrue(t.equal(w[:, :old['side']**2, 36:225], old['weights']['memory.w'][...,36:]))
                self.assertFalse(w[...,225:].any())
                self.assertTrue(t.equal(before['h'][...,:old['side']**2], old['h']))
                self.assertFalse(before['h'][...,old['side']**2:].any())

                # A new record has all 324 symbols. Self-supervision does not
                # train Memory. Teaching this record must activate new columns.
                self.assertEqual(m.commit(SECOND, OK, True)['ref'], 5)
                self.assertEqual(m.source(5)['side'], 18)
                before_lesson = snapshot(m)
                self.assertTrue(t.equal(before_lesson['weights']['memory.w'], w))
                self.assertTrue(m.teach(QUERY, 5)['learned'])
                after = snapshot(m)
                self.assertTrue(after['weights']['memory.w'][...,225:].any())
                self.assertTrue(t.equal(before_lesson['h'], after['h']))
                for k, v in before_lesson['weights'].items():
                    if k != 'memory.w':
                        self.assertTrue(t.equal(v, after['weights'][k]), k)
                trace = m.recall(QUERY, True)
                self.assertEqual(trace['ref'], 5)
                self.assertFalse(trace['executable'])
                for name, grid in trace['maps'].items():
                    side = 18 if name=='memory' else after['side']
                    self.assertEqual(tuple(t.tensor(grid).shape), (side,side))
                    self.assertTrue(set(t.tensor(grid).flatten().tolist()) <= {-1,0,1})
                self.check_scores(m, trace)
                # A narrower record must never replace unknown target columns.
                self.assertTrue(m.teach(QUERY, 3)['learned'])
                self.assertEqual(m.recall(QUERY)['ref'], 3)
                self.assertTrue(t.equal(after['weights']['memory.w'][...,144:],
                                        snapshot(m)['weights']['memory.w'][...,144:]))
                self.check_scores(m, m.recall(QUERY, True))
                self.assertEqual(rows(m)[:4], saved)

    def check_scores(self, m, trace):
        grid = t.tensor(trace['maps']['memory']).double()
        code = grid.flatten()[layout(trace['decoder_side']).flatten().argsort()]
        expected = []
        for ref, _, _, side, blob in rows(m):
            key = t.frombuffer(bytearray(blob), dtype=t.int8).double()
            prefix = code[:len(key)]
            score = (key @ prefix) / (key.norm()*prefix.norm()).clamp_min(1e-12)
            expected.append((float(score), ref, side))
        expected.sort(key=lambda r:-r[0])
        self.assertEqual(len(trace['candidates']), 3)
        for (score, ref, side), actual in zip(expected[:3], trace['candidates']):
            self.assertEqual((actual['ref'], actual['side']), (ref, side))
            self.assertAlmostEqual(actual['score'], score, places=6)

    def test_idempotence_isolation_and_rollback(self):
        p.initialize(self.a, grow_every=2)
        p.initialize(self.b, course='birth', seed=71, grow_every=1, max_side=9)
        untouched = digest(self.b/p.DB)
        with memory(self.a) as m:
            self.assertTrue(m.recall(QUERY)['abstain'])
            m.commit(FIRST, OK, True)
            saved = digest(self.a/p.DB)
            self.assertFalse(m.commit(' '+FIRST, OK+' ', True)['learned'])
            self.assertFalse(m.commit(FIRST, OK)['learned'])
            self.assertRaises(ValueError, m.commit, FIRST, ' ')
            self.assertRaises(ValueError, m.teach, QUERY, 99)
            self.assertRaises(ValueError, m.recall, '')
            self.assertEqual(digest(self.a/p.DB), saved)
            # Fail after record, sample and growth, before durable state update.
            with patch.object(p, 'pack', side_effect=RuntimeError('simulated failure')):
                self.assertRaises(RuntimeError, m.commit, FIRST, ACK, True)
            self.assertEqual(digest(self.a/p.DB), saved)
            self.assertEqual(m.status()['samples'], 1)
            self.assertEqual(m.commit(FIRST, ACK, True)['ref'], 2)
            self.assertTrue(m.teach(QUERY, 1)['learned'])
            saved = digest(self.a/p.DB)
            self.assertEqual(m.teach(QUERY, 1)['reason'], 'duplicate')
            self.assertEqual(m.teach(QUERY, 2)['reason'], 'already_correct')
            self.assertTrue(m.recall(QUERY)['abstain'])  # equal top scores
            self.assertEqual(m.status()['samples'], 3)
            self.assertEqual(digest(self.a/p.DB), saved)
        self.assertRaises(FileExistsError, p.initialize, self.a)
        self.assertEqual(digest(self.b/p.DB), untouched)
        with memory(self.b) as m:
            self.assertEqual(m.status()['samples'], 0)
            self.assertRaises(ValueError, m.source, 1)
            self.assertTrue(m.commit(FIRST, OK)['grew'])
            self.assertFalse(m.commit(RAIN, WET)['grew'])
            self.assertEqual(m.status()['records'], 0)
        self.assertEqual(digest(self.a/p.DB), saved)

    def test_cli_restart(self):
        for mode, path in zip(p.MODES, (self.a, self.b)):
            p.initialize(path, mode=mode, grow_every=1)
            with memory(path) as m:
                m.commit(FIRST, OK, True)
                m.commit(SECOND, ACK, True)
                trace = m.recall(QUERY, True)
            saved = digest(path/p.DB)
            self.assertEqual(child(path, 'recall', QUERY, '--trace'), trace)
            self.assertEqual(digest(path/p.DB), saved)
            updated = child(path, 'commit', RAIN, WET, '--remember')
            self.assertEqual(updated['decoder_side'], 15)
            with memory(path) as m:
                self.assertEqual(m.source(3)['side'], 12)
                self.assertEqual(m.status()['samples'], 3)
                self.assertFalse(m.commit(RAIN, WET, True)['learned'])
                self.assertEqual(m.teach(QUERY, 3)['decoder_side'], 18)
                self.assertEqual(m.recall(QUERY)['ref'], 3)

    def test_invalid_settings(self):
        for options in ({'grow_every':0}, {'max_side':8}, {'max_side':10},
                        {'max_side':39}, {'mode':'other'}):
            self.assertRaises(ValueError, p.initialize, self.a, **options)
            self.assertFalse(self.a.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
