"""Rebuild the paired 35 fixture, changing only the sparse recurrent input."""
import argparse
import csv
import hashlib
import sys
import platform
from dataclasses import replace
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / '35'
sys.path.insert(0, str(LAB))
from corpus35 import t, np
from quick35 import read
from session35 import Session, BGE_ID
from network35 import normalize
from wiring44 import N, LAYOUTS, SEEDS, graph, reach

STAGES = ('A', 'B', 'C0', 'C1')


def signals(loop, texts, data):
    """Use the one-row public interface throughout, including the threshold."""
    prompts = [texts[i] for i in data['probe']]
    pre = [loop.begin(q).signals for q in prompts]
    # A candidate pool is never passed to the subject, even when scoring.
    active, _ = loop.sleep()
    post = [loop.begin(q).signals for q in prompts]
    assert loop.turn == 92
    assert all(t.equal(a.whole, b.whole) and t.equal(a.contribution, b.contribution)
               for a, b in zip(pre, post))
    anchors = t.stack([loop._sense(texts[i]) for i in data['anchors']])
    scale = normalize(loop._subject.person.reply_codes(anchors))

    def direction(x):
        v = (normalize(x) @ scale.T).view(4, 2)
        d = float((v[:, 0] - v[:, 1]).mean())
        return '+' if d > 1e-6 else '-' if d < -1e-6 else '0'

    trits = [t.cat(rows).to(t.int8).numpy() for rows in (
        [s.whole for s in pre], [s.contribution for s in pre],
        [s.displacement for s in pre], [s.displacement for s in post])]
    assert [a.shape for a in trits] == [(32, 1024)] + [(32, 256)] * 3
    votes = np.array([[direction(s.displacement) for s in row] for row in (pre, post)])
    return trits, votes, int(active)


@t.no_grad()
def fit(name, seed, bank):
    texts, encode, data = bank
    both = []
    for story in data['habit']:
        loop = Session(encode.__getitem__, seed, encoder_id=BGE_ID)
        p = loop._subject.person
        c = p.net.c
        wired = graph(name, seed, c.source.numpy())
        if wired is None:
            c.spec = p.net.spec = replace(c.spec, sparse=False)
        else:
            c.source = t.from_numpy(wired)
        for q, r in story:
            loop.finish(loop.begin(texts[q]), texts[r])
        both.append(signals(loop, texts, data))
    # Output order per topic: first history (tight, spare), then second history.
    codes = [np.stack([u[0][i] for u in both]) for i in range(len(STAGES))]
    votes = np.stack([u[1] for u in both]).reshape(2, 2, 16, 2).transpose(1, 2, 0, 3)
    return wired, codes, votes.reshape(2, 16, 4), sum(u[2] for u in both)


def fingerprint(arrays):
    return hashlib.sha256(b''.join(a.tobytes() for a in arrays)).hexdigest()


def sample(seed, bank):
    rows, responses = [], []
    controls = {}
    for name in LAYOUTS:
        wired, trits, votes, active = fit(name, seed, bank)
        if name in ('original', 'five'):
            controls[name] = wired, trits, votes, active
        if name in ('reshape', 'seven_same', 'ten_same'):
            w, z, v, a = controls['original' if name == 'reshape' else 'five']
            assert np.array_equal(w, wired) and a == active
            assert all(np.array_equal(x, y) for x, y in zip(z, trits))
            assert np.array_equal(v, votes)
        if name == 'ten_new':
            assert np.all((wired != controls['five'][0]).sum(axis=1) == 2)
        original = controls['original'][1]
        delta = {k: int(np.count_nonzero(u != v))
                 for k, u, v in zip(STAGES, original, trits)}
        rows.append(dict(seed=seed, layout=name, reach_total=reach(wired), active=active,
                         **delta, c_shift=int(np.count_nonzero(trits[2] != trits[3])),
                         signals_sha256=fingerprint(trits)))
        for i in range(16):
            responses.append(dict(seed=seed, layout=name, topic=i+1,
                                  pre=''.join(votes[0, i]), post=''.join(votes[1, i])))
    return rows, responses


def csv_bytes(rows):
    import io
    f = io.StringIO(newline='')
    writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def main(args):
    if not __debug__:
        raise RuntimeError('Run without -O')
    bank = read()
    s = bank[-1]
    assert s['habit'].shape == (2, 92, 2)
    a, b = s['habit']
    assert np.array_equal(a[:, 0], b[:, 0])
    assert np.array_equal(np.sort(a[:, 1]), np.sort(b[:, 1]))
    assert not set(np.concatenate([s['probe'], s['anchors']])) & set(s['habit'].ravel())
    assert len(set(s['probe'])) == 32 and len(set(s['anchors'])) == 8
    t.use_deterministic_algorithms(True)
    assert t.get_num_threads() == 1
    print('Python', platform.python_version(), 'NumPy', np.__version__, 'torch', t.__version__)
    started = perf_counter()
    table, decisions = [], []
    seeds = (71,) if args.smoke else SEEDS
    for i, seed in enumerate(seeds):
        rows, replies = sample(seed, bank)
        table.extend(rows)
        decisions.extend(replies)
        print(f'{i+1}/{len(seeds)}  seed={seed}  {perf_counter()-started:.1f}s', flush=True)
    if args.smoke:
        print('Controls passed. Smoke does not write results.')
        return
    files = {'circuits.csv': csv_bytes(table), 'decisions.csv': csv_bytes(decisions)}
    for k in files:
        p = args.out / k
        if p.exists() and p.read_bytes() != files[k]:
            raise RuntimeError(f'Different existing {p}. Use --out to preserve both.')
    args.out.mkdir(exist_ok=True, parents=True)
    for k, data in files.items():
        p = args.out / k
        if not p.exists():
            p.write_bytes(data)
        print(k, hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'results')
    parser.add_argument('--smoke', action='store_true')
    main(parser.parse_args())
