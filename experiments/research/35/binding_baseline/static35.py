"""Sentence-local readouts for the original 16-pair binding task only."""
import argparse
from collections import Counter
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from binding35 import inputs, CACHE, MODES
from inclination35 import vectors, data, text
from corpus35 import ROOT, SEEDS, TARGET, histories, np, t, entrance, pack
from metrics35 import save_ev
from route35 import Route, Routing, CONFIG
from network35 import normalize, project
from individual35 import quant

FEATURES = ('frozen512', 'ternary1024', 'char1', 'char2')
READOUTS = ('cosine', 'linear')
STATIC = ('static32', 'static92')


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-15)


def counts(sentence, width):
    # Punctuation separates runs, so a bigram never crosses a delimiter.
    return Counter(s[i:i+width] for s in re.findall(r'[^\W_]+', sentence)
                   for i in range(len(s)-width+1))


def bag_features(training, views, active, width):
    rows = [counts(s, width) for s in training]
    vocab = sorted({term for row in rows for term in row})
    def vector(values):
        length = math.sqrt(sum(v*v for v in values.values()))
        # Out-of-vocabulary entries count in the norm but not the dot product.
        return np.array([values[token] for token in vocab], dtype='float64') / max(length, 1.)
    test = []
    for words, use in zip(views.T, active):
        parts = [counts(s, width) for s in words]
        difference = parts[2].copy()
        difference.subtract(parts[3])  # Preserve negative counts.
        test.append(np.stack([vector(x) for x in (*parts, difference if use else parts[0])]))
    return np.stack([vector(r) for r in rows]), np.stack(test).swapaxes(0, 1)


def centroids(training, test, labels):
    """Classifier has an action label for every training example, not any test label."""
    assert training.shape[0] == 32 and test.shape[:2] == (5,32)
    assert np.array_equal(np.bincount(labels), [16,16])
    m = np.stack([training[labels == a].mean(0) for a in (0,1)])
    w = np.stack((unit(m)[0]-unit(m)[1], m[0]-m[1]))
    return np.array([[w @ q for q in row] for row in test]).transpose(2,0,1)


def static(q, r, ask):
    """No action labels. This method receives only actual question and reply codes."""
    x, y = normalize(q.double()), r.double()
    mu = x.mean(0)
    scatter = (x-mu).T @ (y-y.mean(0))
    query = normalize(ask.double())
    batch = quant((query-mu) @ scatter)
    # Check that the vectorized calculation agrees with one query at a time.
    alone = t.stack([quant((z-mu) @ scatter) for z in query.flatten(0,1)]).reshape_as(batch)
    assert t.equal(batch, alone)
    return batch.to(t.int8)


def old_facts():
    # The 60 pre-existing facts are the only additional training observations.
    with np.load(ROOT/'frozen.npz', allow_pickle=False) as f:
        raw = f['raw']
        selected = t.from_numpy(np.concatenate([raw[:60], raw[220:280]]))
    return entrance(selected)[1]


@t.no_grad()
def run(out):
    out.mkdir(parents=True, exist_ok=True)
    # No polarity pairing file is opened in this program. The query dimension
    # is the pre-existing anonymous, hash-sorted order of the 32 single inputs.
    frozen = inputs()
    with np.load(CACHE, allow_pickle=False) as f:
        words, active = f['text'], f['active']
    training_words = text()
    h512 = vectors()[1]
    f512 = old_facts()
    supervised, controls, targets = [], [], []
    for seed in SEEDS:
        circuit = Routing(CONFIG['linear_ctx'], seed)
        tri_query = t.stack([project(part, Route(), seed) for part in frozen])
        hkey, fkey = [project(v, Route(), seed) for v in (h512, f512)]
        base = histories(seed)[0][0]
        for fold in range(3):
            q, y, _, held, _ = data(fold, seed)
            assert len(q) == 32 and not set(held).intersection(y[:2].ravel())
            # Identical training distributions are accumulated in a fixed order.
            order = q.argsort()
            idx = q[order]
            labels = (y[:2, order] - 48) % 2
            assert np.array_equal(labels[0], 1-labels[1])
            features = [(unit(h512[idx].double().numpy()), unit(frozen.double().numpy())),
                        (unit(hkey[idx].double().numpy()), unit(tri_query.double().numpy()))]
            features.extend(bag_features(training_words[idx], words, active, n) for n in (1, 2))
            supervised.append(np.stack([np.stack([centroids(x, z, target) for target in labels], axis=1)
                                        for x, z in features]))
            signals = []
            for habit, fact in np.ndindex(2, 2):
                mapping = base.copy()
                if fact:
                    mapping[TARGET,1] = mapping[TARGET.reshape(-1,2)[:,::-1].ravel(),1]
                question = hkey[q]
                reply = circuit.content(hkey[y[habit]])
                fx = fkey[mapping[:,0]]
                fy = circuit.content(fkey[60+mapping[:,1]])
                # Centered moments are invariant to episode order. No class
                # bit or task flag is passed to either static() invocation.
                signals.append(t.stack([static(question, reply, tri_query),
                                        static(t.cat((fx,question)), t.cat((fy,reply)), tri_query)]))
            controls.append(t.stack(signals).reshape(2,2,2,5,32,256).numpy())
            targets.append(circuit.content(hkey[held]).to(t.int8).numpy())
        print('Completed', seed, flush=True)
    scores = np.stack(supervised).reshape(5,3,4,2,2,5,32)
    emitted = np.stack(controls).reshape(5,3,2,2,2,5,32,256)
    assert np.array_equal(emitted[:,:,:,:,0], emitted[:,:,:,:1,0].repeat(2,axis=3))
    assert np.array_equal(scores[:,:,:,:,0], -scores[:,:,:,:,1])
    for j in (0,2,3):
        assert (scores[:,:,j] == scores[:1,:,j]).all()
    # Omit duplicated fact-world axes for supervised features and static32.
    # The verifier restores them only to apply the common 480-group denominator.
    evidence = dict(centroid=scores, static32=pack(emitted[:,:,:,0,0]),
                    static92=pack(emitted[:,:,:,:,1]),
                    targets=pack(np.stack(targets).reshape(5,3,8,256)), seeds=np.array(SEEDS),
                    modes=np.array(MODES), features=np.array(FEATURES), readouts=np.array(READOUTS))
    save_ev(out, 'evidence', evidence)
    print('Evidence bytes', (out/'evidence.npz').stat().st_size, flush=True)


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=HERE)
    run(p.parse_args().out)
