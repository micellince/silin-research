"""Post hoc, no neural features or action labels. Pairing key is evaluation-only."""
from static35 import (HERE, ROOT, CACHE, SEEDS, TARGET, MODES, text, data, counts,
                      histories, bag_features, np, t, argparse, Path, save_ev)
from corpus35 import save, json


def responses(replies):
    raw = [counts(s, 1) for s in replies]
    vocab = sorted({ch for row in raw for ch in row})
    def encode(sentences):
        output = []
        for line in sentences:
            bag = counts(line, 1)
            length = max(float(np.sqrt(sum(u*u for u in bag.values()))), 1.)
            output.append([bag[ch]/length for ch in vocab])
        return np.asarray(output)
    return encode(replies), encode


def predict(questions, answers, views, active):
    x, q = bag_features(questions, views, active, 1)
    y, encode = responses(answers)
    mu = x.mean(0)
    xc = x - mu
    yc = y - y.mean(0)
    matrix = xc.T @ yc
    predicted = np.stack([np.stack([(u-mu) @ matrix for u in view]) for view in q])
    direct = (q - mu) @ xc.T @ yc
    assert np.allclose(predicted, direct, atol=1e-12, rtol=0)
    return predicted, encode


def margins(predicted, encode, held):
    candidate = encode(held)
    # Unknown characters are zero in a prediction, but count towards the
    # held-out reply norm, which has already been taken in encode().
    v = predicted / np.maximum(np.linalg.norm(predicted, axis=-1, keepdims=True), 1e-15)
    sims = (v @ candidate.T).reshape(5,32,4,2)
    return (sims[..., 0]-sims[..., 1]).mean(-1)


def generate():
    with np.load(CACHE,allow_pickle=False) as z:
        views, active = z['text'], z['active']
    with np.load(ROOT/'frozen.npz',allow_pickle=False) as z:
        sentences = z['texts']
        facts, answer = sentences[:60], sentences[220:280]
    words = text()
    output = np.zeros((5,3,2,2,2,5,32))
    for i, seed in enumerate(SEEDS):
        history = histories(seed)[0][0]
        for fold in range(3):
            q, y, _, held, _ = data(fold, seed)
            for h in (0,1):
                x, r = words[q], words[y[h]]
                # Generation never takes a class label. Held-out wording
                # cannot affect the already fixed sentence-local prediction.
                pred, encode = predict(x,r,views,active)
                output[i,fold,h,:,0] = margins(pred, encode, words[held])
                for j in (0,1):
                    ids = history.copy()
                    if j:
                        ids[TARGET,1] = history[TARGET.reshape(-1,2)[:,::-1].ravel(),1]
                    pred, encode = predict(np.r_[facts[ids[:,0]],x], np.r_[answer[ids[:,1]],r],
                                           views,active)
                    output[i,fold,h,j,1] = margins(pred, encode, words[held])
    return output


def evaluate(scores):
    with np.load(CACHE,allow_pickle=False) as z:
        sentences = list(z['text'][0])
    pairs = json.loads((ROOT/'polarity/questions.json').read_text())
    order = np.array([[sentences.index(x) for x in pair] for pair in pairs])
    assert np.array_equal(np.sort(order.ravel()), np.arange(32))
    report = dict(equal_counts=sum(counts(a,1) == counts(b,1) for a,b in pairs))
    for h, name in enumerate(('lexical32','lexical92')):
        a = scores[:,:,:,:,h][...,order]
        aligned = a * np.array([[1,-1],[-1,1]])[None,None,:,None,None,None,:]
        ok = (aligned>1e-6).all((2,-1))
        bad = (aligned< -1e-6).all((2,-1))
        delta = aligned.mean((2,-1))
        report[name] = {}
        for j, mode in enumerate(MODES):
            report[name][mode] = dict(four=int(ok[:,:,:,j].sum()), reversed=int(bad[:,:,:,j].sum()),
                                     relative=int((delta[:,:,:,j]>1e-6).sum()),
                                     topics=ok[:,:,:,j].sum((0,1,2)).tolist())
        print(name,*[r['four'] for r in report[name].values()])
    return report


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=HERE)
    out = p.parse_args().out
    out.mkdir(exist_ok=True,parents=True)
    scores = generate()
    save_ev(out, 'lexical', dict(scores=scores,seeds=np.array(SEEDS),modes=np.array(MODES)))
    save(out/'lexical.json', evaluate(scores))
