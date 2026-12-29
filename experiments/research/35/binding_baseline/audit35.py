"""Independent scoring. The pairing key is opened only after predictions exist."""
from static35 import (HERE, MODES, SEEDS, FEATURES, READOUTS, STATIC, ROOT, TARGET,
                      Routing, Route, CONFIG, project, inputs, vectors, text, data,
                      histories, old_facts, bag_features, np, t, argparse, Path)
from binding35 import FOLDER, SOURCE, CACHE, report as original_report
from corpus35 import save, unpack, json

EPS = 1e-6


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15)


def decode(signal, anchors):
    assert signal.shape == (5,3,2,2,5,32,256)
    out = np.empty(signal.shape[:-1], dtype=np.float64)
    for i, j in np.ndindex(5,3):
        y = norm(signal[i,j].astype(np.float64))
        candidates = norm(anchors[i,j].astype(np.float64))
        # Each of the four held-out phrasings contributes one vote.
        vector = (candidates[::2] - candidates[1::2]).mean(0)
        out[i,j] = y @ vector
    return out


def check_centroids(train, query, labels, saved):
    # Compute per-class kernels directly, without using the fitted classifier.
    parts = []
    for action in (0,1):
        a = train[labels == action]
        avg = (query @ a.T).mean(-1)
        parts.append(np.stack((avg/np.sqrt((a @ a.T).mean()), avg)))
    assert np.allclose(parts[0]-parts[1], saved, atol=1e-12, rtol=0)


def check_static(x, y, ask, saved):
    # Direct sum of contributions from individual observations, not the saved
    # centered scatter matrix. All products and thresholds use float64.
    x = norm(x.astype(np.float64))
    y = y.astype(np.float64)
    gram = (ask - x.mean(0)) @ (x - x.mean(0)).T
    out = norm(gram @ (y-y.mean(0))) * 16
    symbols = np.sign(out) * (np.abs(out) > .42)
    assert np.array_equal(symbols, saved)


def reconstruct(ev, old):
    assert tuple(ev['seeds']) == SEEDS and tuple(ev['modes']) == MODES
    assert tuple(ev['features']) == FEATURES and tuple(ev['readouts']) == READOUTS
    assert np.array_equal(ev['targets'], old['targets'])
    targets = unpack(ev['targets'], 256)
    signal = unpack(old['signal'], 256)
    ask = unpack(old['input'], 1024)
    static32 = unpack(ev['static32'], 256)
    static92 = unpack(ev['static92'], 256)
    scores = ev['centroid']
    assert scores.shape == (5,3,4,2,2,5,32)
    assert np.array_equal(scores[:,:,:,:,0], -scores[:,:,:,:,1])
    f512, h512, x = old_facts(), vectors()[1], inputs()
    corpus = text()
    with np.load(CACHE) as z:
        views, active = z['text'], z['active']
    for i, seed in enumerate(SEEDS):
        circuit = Routing(CONFIG['linear_ctx'], seed)
        tx = t.stack([project(row, Route(), seed) for row in x])
        assert np.array_equal(tx.numpy(), ask[i])
        queries = norm(ask[i].astype(np.float64))
        facts = project(f512, Route(), seed)
        habits = project(h512, Route(), seed)
        history = histories(seed)[0][0]
        for j in range(3):
            q, y, _, _, _ = data(j, seed)
            types = [(norm(h512[q].double().numpy()), norm(x.double().numpy())),
                     (norm(habits[q].double().numpy()), queries)]
            types.extend(bag_features(corpus[q], views, active, n) for n in (1,2))
            for h in (0,1):
                for f, (training, test) in enumerate(types):
                    check_centroids(training, test, y[h]%2, scores[i,j,f,:,h])
                rx = habits[q].numpy()
                ry = circuit.content(habits[y[h]]).numpy()
                check_static(rx, ry, queries, static32[i,j,h])
                for fact in (0,1):
                    aligned = history.copy()
                    if fact:
                        aligned[TARGET,1] = history[TARGET.reshape(-1,2)[:,::-1].ravel(),1]
                    xx = facts[aligned[:,0]].numpy()
                    yy = circuit.content(facts[60+aligned[:,1]]).numpy()
                    check_static(np.vstack((xx,rx)), np.vstack((yy,ry)), queries, static92[i,j,h,fact])
    values = {k: decode(signal[...,j,:], targets) for j,k in enumerate(('B','C'))}
    values['static32'] = decode(np.repeat(static32[:,:,:,None], 2, axis=3), targets)
    values['static92'] = decode(static92, targets)
    for f, feature in enumerate(FEATURES):
        for r, readout in enumerate(READOUTS):
            values[feature+'_'+readout] = np.repeat(scores[:,:,f,r,:,None], 2, axis=3)
    return values, list(views[0]), int(active.sum())


def evaluate(values, sentences, active):
    pairs = np.array([[sentences.index(s) for s in row]
                      for row in json.loads((SOURCE/'questions.json').read_text())])
    assert pairs.shape == (16,2) and np.array_equal(np.sort(pairs.ravel()), np.arange(32))
    source = json.loads((FOLDER/'scores.json').read_text())
    assert source['routed'] == active
    good, signed = {}, {}
    for name, raw in values.items():
        v = raw[..., pairs]
        z = np.stack((v[:,:,0,...,0], -v[:,:,0,...,1], -v[:,:,1,...,0], v[:,:,1,...,1]), -1)
        assert z.shape == (5,3,2,5,16,4)
        signed[name] = z
        good[name] = (z > EPS).all(-1)
    results = {}
    for name, z in signed.items():
        results[name] = row = {}
        print(name.ljust(23), end=' ')
        for j, view in enumerate(MODES):
            aligned = z[:,:,:,j]
            ok = good[name][:,:,:,j]
            delta = aligned.mean(-1)
            assert ok.size == 480
            metrics = dict(four=int(ok.sum()), reversed=int((aligned < -EPS).all(-1).sum()),
                           relative=int((delta > EPS).sum()), ties=int((np.abs(delta) <= EPS).sum()),
                           topics=ok.sum((0,1,2)).tolist(),
                           both_with_B=int((ok & good['B'][:,:,:,j]).sum()),
                           both_with_C=int((ok & good['C'][:,:,:,j]).sum()))
            row[view] = metrics
            if name in ('B','C'):
                for k in ('four','relative','reversed','ties','topics'):
                    assert source[view][name][k] == metrics[k], (name,view,k,source[view][name][k],metrics[k])
            print('%3d' % metrics['four'], end=' ')
        print()
    return results


def main(out, compare):
    with np.load(out/'evidence.npz', allow_pickle=False) as f:
        ev = dict(f)
    if compare:
        with np.load(compare/'evidence.npz', allow_pickle=False) as f:
            assert set(f.files) == set(ev)
            for k in ev:
                assert np.array_equal(ev[k],f[k]), k
    with np.load(FOLDER/'evidence.npz', allow_pickle=False) as f:
        old = dict(f)
    values, sentences, active = reconstruct(ev, old)
    print('Original audit')
    assert original_report(old) == json.loads((FOLDER/'scores.json').read_text())
    print('Four of four: original, first, matched, other, contrast')
    output = evaluate(values, sentences, active)
    save(out/'scores.json', output)
    print('Original scores, anonymous inputs, class means and static readouts verified.')


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=HERE)
    p.add_argument('--compare', type=Path)
    a = p.parse_args()
    main(a.out, a.compare)
