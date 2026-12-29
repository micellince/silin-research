"""Exploratory cue-position test. Reuses the original learner and the fixed probes' scale."""
import argparse
from pathlib import Path
import sys

from run44 import (HERE, LAB, Session, BGE_ID, np, t, normalize, read, csv_bytes,
                   graph, SEEDS)

MODELS = ('original', 'five', 'volume', 'ten_new')
VIEWS = ('new_first', 'new_last', 'new_only', 'old_only')


def isolate(message, which):
    # Explicit boundaries are assumed in this fixture. No task answer or time table.
    issue, a, b, question = message.rstrip('？').split('。')
    utterances = [fragment[len(which):] for fragment in (a, b) if fragment.startswith(which)]
    if len(utterances) != 1:
        raise ValueError('Cannot uniquely identify a notice')
    return '。'.join([issue, utterances[0], question]) + '？'


def prompts():
    items = [s.split('\t') for s in (HERE/'topics.tsv').read_text(encoding='utf8').splitlines()]
    assert len(items) == 16 and len(set(q for _,q in items)) == 16
    out = {key: [] for key in VIEWS}
    for noun, issue in items:
        times = [f'离{noun}还有十分钟', f'离{noun}还有三个星期']
        for j in range(2):
            new, old = '新通知说' + times[j], '旧通知说' + times[1-j]
            front = '。'.join([issue, new, old, '换你会怎么办？'])
            back = '。'.join([issue, old, new, '换你会怎么办？'])
            assert sorted(front) == sorted(back)
            out['new_first'].append(front)
            out['new_last'].append(back)
            for tag, key in (('新通知说', 'new_only'), ('旧通知说', 'old_only')):
                assert isolate(front, tag) == isolate(back, tag)
                out[key].append(isolate(front, tag))
    assert all(out['new_only'][i] == out['old_only'][i^1] for i in range(32))
    return out


def material(encode=False, factory=prompts, prefix='notice', n=96, verify=None):
    views = factory()
    strings = list(dict.fromkeys(s for name in views for s in views[name]))
    assert len(strings) == n
    reference = HERE/f'{prefix}-text.txt'
    cache = HERE/f'{prefix}-vectors.npy'
    raw = ('\n'.join(strings) + '\n').encode()
    if encode:
        sys.path.insert(0, str(LAB.parent/'28'))
        from lab import Encoder
        model = Encoder()  # The two locally supplied files are checksum-checked.
        if verify:
            verify(model.tok, views)
        arr = np.stack([model(s).numpy() for s in strings])
        if reference.exists() or cache.exists():
            assert reference.read_bytes() == raw
            assert np.array_equal(np.load(cache, allow_pickle=False), arr)
        else:
            reference.write_bytes(raw)
            np.save(cache, arr, allow_pickle=False)
    assert reference.read_bytes() == raw
    matrix = np.load(cache, allow_pickle=False)
    assert matrix.shape == (n, 512) and matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    return views, {s:t.from_numpy(v.copy()) for s,v in zip(strings, matrix)}


@t.no_grad()
def probe(name, seed, bank, views):
    keys = list(views)
    texts, enc, data = bank
    output = {v:[] for v in keys}
    for story in data['habit']:
        session = Session(enc.__getitem__, seed, encoder_id=BGE_ID)
        subject = session._subject.person
        circuit = subject.net.c
        circuit.source = t.from_numpy(graph(name, seed, circuit.source.numpy()))
        for q,y in story:
            session.finish(session.begin(texts[q]), texts[y])
        session.sleep()
        # No future observations or anchors are passed to begin().
        signals = {q: session.begin(q).signals.displacement
                   for q in dict.fromkeys(x for key in keys for x in views[key])}
        ref = normalize(subject.reply_codes(t.stack([session._sense(texts[i])
                                                    for i in data['anchors']])))
        for key in keys:
            chars = []
            for q in views[key]:
                sims = (normalize(signals[q]) @ ref.T).view(4, 2)
                gap = float((sims[:, 0] - sims[:, 1]).mean())
                chars.append('+' if gap > 1e-6 else '-' if gap < -1e-6 else '0')
            output[key].append(chars)
        assert session.turn == 92
    for i in range(16):
        record = dict(seed=seed, layout=name, topic=i+1)
        for k in keys:
            record[k] = ''.join(''.join(side[2*i:2*i+2]) for side in output[k])
        yield record


def main(args):
    if not __debug__:
        raise RuntimeError('Run without -O')
    t.use_deterministic_algorithms(True)
    views, vectors = material(args.encode)
    if args.encode:
        print('Verified 96 synthetic notices and embeddings.')
        return
    bank = read()
    assert not set(vectors).intersection(bank[0])
    bank[1].update(vectors)
    records = []
    for seed in SEEDS:
        for name in MODELS:
            records.extend(probe(name, seed, bank, views))
        print('Completed',seed,flush=True)
    raw = csv_bytes(records)
    out = args.out / 'notices.csv'
    if out.exists():
        assert out.read_bytes() == raw
    else:
        out.parent.mkdir(exist_ok=True,parents=True)
        out.write_bytes(raw)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=HERE/'results')
    ap.add_argument('--encode', action='store_true', help='Build or check the optional local ONNX cache')
    main(ap.parse_args())
