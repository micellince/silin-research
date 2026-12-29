"""Diagnose role binding with within-utterance views. No task label is available."""
import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path

from joint35 import ROOT, OUT, SEEDS, t, np, material, save_ev, save, normalize
from corpus35 import entrance, pack, unpack
from network35 import project
from route35 import Route
from continuing35 import Continuing
from walk35 import compare

FOLDER = OUT/'binding'
SOURCE = ROOT/'polarity'
CACHE = ROOT/'clause35.npz'
MODES = ('original', 'first', 'matched', 'other', 'contrast')


def overlap(a, b):
    return next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a),len(b)))


def views(sentence):
    """A deliberately limited fragment binding test, not a general parser."""
    parts = [p for p in re.split('[，。！？；]', sentence) if p]
    scores = [(overlap(parts[i][::-1], parts[j][::-1]), i, j)
              for i, j in itertools.combinations(range(len(parts)), 2)]
    scores.sort(reverse=True)
    unchanged = ([sentence]*4, False)
    if len(scores) < 2 or scores[0][0] < 2 or scores[0][0] == scores[1][0]:
        return unchanged
    _, i, j = scores[0]
    remain = [p for n,p in enumerate(parts) if n not in (i,j)]
    first, second = [max(overlap(parts[k],p) for p in remain) for k in (i,j)]
    if first == second or max(first,second) < 2:
        return unchanged
    def without(k):
        return '，'.join(p for n,p in enumerate(parts) if n != k)+'？'
    matched, other = (i,j) if first > second else (j,i)
    return [sentence, without(j), without(other), without(matched)],True


def text_views():
    for s in ('木梳马上交货，竹筷下个月交货。账本摔坏了，怎么办？',
              '木梳马上交货，竹筷下个月上架。木梳印歪了，怎么办？',
              '木梳马上交货，竹筷下个月交货。木梳印歪了，竹筷有裂缝，怎么办？'):
        assert views(s) == ([s]*4,False)
    with np.load(SOURCE/'cache.npz') as data:
        txt = data['text']
        assert list(txt) == sorted(txt,key=lambda s:hashlib.sha256(s.encode()).hexdigest())
    parsed, active = zip(*(views(s) for s in txt))
    return np.array(parsed).T.copy(), np.array(active)


def encode():
    from demo35 import encoder
    bank = encoder()
    txt, active = text_views()
    raw = np.stack([np.stack([bank(s).numpy() for s in row]) for row in txt])
    with np.load(SOURCE/'cache.npz') as data:
        assert np.array_equal(data['raw'],raw[0])
        checks = data['checks']
    save_ev(ROOT, CACHE.stem, dict(text=txt, active=active, raw=raw, checks=checks))


def inputs():
    txt, active = text_views()
    with np.load(CACHE) as f, np.load(SOURCE/'cache.npz') as src:
        assert np.array_equal(txt, f['text']) and np.array_equal(active, f['active'])
        assert np.array_equal(src['raw'], f['raw'][0]) and src['checks'] == f['checks']
        raw = t.tensor(f['raw'])
    centered = entrance(raw)[1]
    # No twin question is available here. Both views came from *one* input.
    contrast = normalize(raw[2] - raw[3])
    contrast[~active] = centered[0,~active]
    return t.cat([centered, contrast[None]])


@t.no_grad()
def run():
    x = inputs()
    codings, signals, anchors = [], [], []
    for seed in SEEDS:
        z = t.stack([project(row, Route(),seed) for row in x])
        codings.append(z.numpy())
        for fold in range(3):
            code, streams, _, held, *_ = material(seed, fold)
            for story in streams['interleaved']:
                net = Continuing(seed)
                log = [(code[a],code[b]) for a,b in story]
                for event in log: net.commit(*event)
                assert net.sleep(log)
                # Exactly as in the blinded run, send one input in each invocation.
                branch = []
                for row in z:
                    branch.append(t.stack([t.cat(net.forecast(s)[1:]) for s in row]))
                signals.append(t.stack(branch).numpy())
                assert net.turn == 92
            anchors.append(net.person.reply_codes(code[held]).numpy())
        print('Reconstructed',seed,flush=True)
    return dict(signal=pack(np.stack(signals).reshape(5,3,2,2,5,32,2,256)),
                input=pack(np.stack(codings)), targets=pack(np.stack(anchors).reshape(5,3,8,256)))


def report(ev):
    text, active = text_views()
    ha = list(text[0])
    motion = np.array([[ha.index(s) for s in pair] for pair in
                       json.loads((SOURCE/'questions.json').read_text())])
    assert np.array_equal(np.sort(motion.ravel()),np.arange(32))
    raw = inputs().numpy()
    sens = unpack(ev['input'],1024)
    sig = unpack(ev['signal'],256)
    targets = unpack(ev['targets'],256)
    with np.load(SOURCE/'signals.npz') as orig:
        for h,name in enumerate(('B','C')):
            assert np.array_equal(unpack(orig[name],256),sig[:,:,:,:,0,:,h])
    # Decode captured trits only after all predictions. No action template
    # enters projection or training. Ties count as abstentions.
    values = np.zeros(sig.shape[:-1])
    for i, j in np.ndindex(5,3):
        y = t.tensor(sig[i,j],dtype=t.float32).reshape(-1,256)
        ref = normalize(t.tensor(targets[i,j],dtype=t.float32))
        values[i,j] = compare(y,ref).numpy().reshape(values[i,j].shape)
    values = values.swapaxes(-2,-1)[...,motion]
    with np.load(SOURCE/'margins.npz') as f:
        for h,name in enumerate(('B','C')):
            assert np.allclose(f[name],values[:,:,:,:,0,h],rtol=0,atol=1.e-6)
    signed = values*np.array([[1,-1],[-1,1]])[None,None,:,None,None,None,None,:]
    good = (signed>1.e-6).all((2,-1))
    bad = (signed< -1.e-6).all((2,-1))
    delta = signed.mean((2,-1))
    def diff(a):
        return float((a[...,motion[:,0],:] != a[...,motion[:,1],:]).mean())
    out = {'routed':int(active.sum())}
    for k, tag in enumerate(MODES):
        row = dict(cosine=float((raw[k,motion[:,0]]*raw[k,motion[:,1]]).sum(-1).mean()),
                   input_changes=diff(sens[:,k]))
        for j, head in enumerate(('B','C')):
            a,b,d = [v[:,:,:,k,j] for v in (good,bad,delta)]
            assert d.size == 480
            row[head] = dict(four=int(a.sum()),reversed=int(b.sum()),
               relative=int((d>1.e-6).sum()),ties=int((np.abs(d)<=1.e-6).sum()),
               changes=diff(sig[:,:,:,:,k,:,j]),topics=a.sum((0,1,2)).tolist(),
               per_topic_delta=d.mean((0,1,2)).tolist(),mean_delta=float(d.mean()))
        out[tag]=row
        print(tag,round(row['cosine'],4),round(row['input_changes'],3),
              *[(d['four'],d['relative'],d['reversed'],round(d['changes'],3))
                for d in (row['B'],row['C'])])
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=FOLDER)
    p.add_argument('--encode',action='store_true')
    p.add_argument('--verify',action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.encode: encode()
    if not args.verify: save_ev(args.out,'evidence',run())
    with np.load(args.out/'evidence.npz') as f:
        save(args.out/'scores.json',report(dict(f)))
