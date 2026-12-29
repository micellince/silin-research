"""Can independent readers recover the two positions or the effective deadline?"""
import argparse
from pathlib import Path

from run44 import HERE, BGE_ID, Session, graph, read, SEEDS, t, np, csv_bytes
from review44 import material
from length44 import prompts as long_prompts

# Order within a topic: new first tight, new first spare, new last tight, new last spare.
Y = np.tile(np.array([[1,1,1], [1,-1,-1], [-1,-1,1], [-1,1,-1]], float), (16,1))
SYMBOLS = {-1:'-', 0:'0', 1:'+'}


def cases():
    long, bank = material(False, long_prompts, 'length', 256)
    short, short_bank = material()
    assert set(bank).isdisjoint(short_bank) or all(
        t.equal(bank[s], short_bank[s]) for s in set(bank) & set(short_bank))
    bank.update(short_bank)
    examples = []
    for views, prefix, time in [(long, 'conflict_', '十五分钟'), (short, 'new_', '十分钟')]:
        for i in range(16):
            block = [views[prefix + side][2*i+j] for side in ('first','last') for j in (0,1)]
            assert all(sorted(s) == sorted(block[0]) for s in block)
            for j, s in enumerate(block):
                new, old = s.index('新通知'), s.index('旧通知')
                tight, spare = s.index(time), s.index('三个星期')
                left = 1 if new < old else -1
                early = 1 if tight < spare else -1
                valid = 1 if time in next(v for v in s.split('。') if v.startswith('新通知')) else -1
                assert tuple(Y[j]) == (left, early, valid) and valid == left * early
            examples.extend(block)
    assert len(set(examples)) == len(examples) == 128
    return examples, bank


def predict(features):
    """Fit all three readers on 15 long-form topics, score each test row alone."""
    x = np.asarray(features, dtype=np.float64)
    assert x.shape[0] == 128 and x.ndim == 2 and np.isfinite(x).all()
    out = np.zeros((128,3))
    for i in range(16):
        keep = np.arange(64)//4 != i
        test = np.flatnonzero(~keep)
        idx = np.r_[test, test+64]
        train, y = x[:64][keep], Y[keep]
        assert len(train)==60 and np.all(y.sum(0)==0)
        center = train.mean(0)
        train = train - center
        norm = np.square(train).sum()/60
        if norm > 1e-12:
            gram = (train @ train.T)/norm
            alpha = np.linalg.solve(gram + .01*np.eye(60), y)
            out[idx] = (((x[idx]-center) @ train.T)/norm) @ alpha
    assert np.isfinite(out).all()
    signs = np.sign(np.where(abs(out) <= 1e-9, 0, out)).astype(int)
    return np.column_stack([signs, signs[:,0] * signs[:,1]])


def records(features, stage, seed=0, layout='shared', person=0):
    results = predict(features).reshape(2, 16, 4, 4)
    for mode, items in zip(('15min','10min'), results):
        for i, block in enumerate(items):
            votes = [''.join(SYMBOLS[z] for z in col) for col in block.T]
            yield dict(seed=seed, layout=layout, person=person, stage=stage, test=mode,
                       topic=i+1, L=votes[0], T=votes[1], direct=votes[2], composed=votes[3])


@t.no_grad()
def run():
    t.use_deterministic_algorithms(True)
    assert t.get_num_threads()==1
    examples, bank = cases()
    vocab = sorted(set(''.join(examples)))
    counts = [[s.count(ch) for ch in vocab] for s in examples]
    positions = np.tile(Y[:,:2], (2,1))
    rows = list(records(counts, 'bag'))
    rows.extend(records(positions, 'positions'))
    rows.extend(records([bank[s].numpy() for s in examples], 'BGE'))
    texts, enc, data = read()
    assert not set(examples).intersection(texts)
    enc.update(bank)
    for seed in SEEDS:
        common = Session(enc.__getitem__, seed, encoder_id=BGE_ID)
        inputs = t.stack([common._sense(s) for s in examples]).numpy()
        rows.extend(records(inputs, 'input', seed))
        for layout in ('original', 'ten_new'):
            for who, story in enumerate(data['habit'], 1):
                session = Session(enc.__getitem__, seed, encoder_id=BGE_ID)
                c = session._subject.person.net.c
                c.source = t.from_numpy(graph(layout, seed, c.source.numpy()))
                for q,r in story:
                    session.finish(session.begin(texts[q]), texts[r])
                session.sleep()
                # Identical state for all probes. No answer, location or partner is passed.
                batch = [session.begin(s).signals for s in examples]
                assert session.turn == 92
                for key, attr in zip('ABC', ('whole','contribution','displacement')):
                    array = t.cat([getattr(v,attr) for v in batch]).numpy()
                    assert array.shape == (128, 1024 if key=='A' else 256)
                    rows.extend(records(array, key, seed, layout, who))
    return rows


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE/'results')
    path = parser.parse_args().out/'probe.csv'
    data = csv_bytes(run())
    if path.exists():
        assert path.read_bytes() == data
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print('Wrote or verified', len(data.splitlines())-1, 'topic rows')
