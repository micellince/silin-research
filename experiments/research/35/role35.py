"""A frozen role-binding probe. Only the scorer uses the 2 by 2 grid."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from binding35 import views, ROOT, OUT, SEEDS, material, save_ev, save
from corpus35 import t, np, pack, unpack, entrance
from continuing35 import Continuing
from route35 import Route
from network35 import normalize, project
from walk35 import compare

FILE = ROOT/'role_holdout/questions.json'
CACHE = ROOT/'role35.npz'
FOLDER = OUT/'role'
MODES = ('original','first','matched','other','contrast','minus_stem','whole_minus_other')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    for line in (ROOT/'role-plan.sha256').read_text().splitlines():
        digest, name = line.split()
        assert sha(ROOT/name) == digest, name
    table = json.loads(FILE.read_text())
    assert np.shape(table) == (24,5)
    sentences = [q for row in table for q in row[1:]]
    assert len(set(sentences)) == 96
    return sorted(sentences, key=lambda q: hashlib.sha256(q.encode('utf8')).hexdigest())


def render(s):
    arr, active = views(s)
    stem = s
    if active:
        a, b = [re.split('[，。！？；]',q[:-1]) for q in arr[2:4]]
        common = [w for w in a if w in b]
        stem = '，'.join(common)+'？'
    return [*arr,stem], active


def strings():
    rows, active = zip(*(render(q) for q in verify()))
    return np.array(rows).T.copy(), np.array(active)


def encode():
    from demo35 import encoder
    enc = encoder()
    txt, active = strings()
    raw = np.stack([np.stack([enc(s).numpy() for s in v]) for v in txt])
    with np.load(ROOT/'frozen.npz') as f: checks=f['checks']
    save_ev(ROOT,CACHE.stem,dict(text=txt,raw=raw,active=active,sha=sha(FILE),checks=checks))


def inputs():
    txt, active = strings()
    with np.load(CACHE) as f, np.load(ROOT/'frozen.npz') as parent:
        assert f['sha'].item() == sha(FILE) and f['checks'] == parent['checks']
        assert np.array_equal(txt,f['text']) and np.array_equal(active,f['active'])
        raw = t.tensor(f['raw'])
        assert raw.shape == (5,96,512) and t.isfinite(raw).all()
    parts = [v for v in entrance(raw[:4])[1]]
    for a,b in ((2,3),(2,4),(0,3)):
        x = normalize(raw[a]-raw[b])
        x[~active] = parts[0][~active]
        parts.append(x)
    result = t.stack(parts)
    assert t.equal(result[:,~active], result[:1,~active].expand(len(MODES),-1,-1))
    return result


@t.no_grad()
def predict():
    # Every element of the batch is an independent hypothesis at the same time.
    # No aggregation over questions. Direct one-at-a-time reads are checked too.
    raw = inputs()
    signals, targets, single, sensory = [], [], [], []
    for seed in SEEDS:
        z = t.stack([project(batch,Route(),seed) for batch in raw])
        sensory.append(z.numpy())
        for fold in range(3):
            code, streams, _, held, *_ = material(seed,fold)
            for story in streams['interleaved']:
                obj = Continuing(seed)
                events = [(code[a],code[b]) for a,b in story]
                for event in events: obj.commit(*event)
                assert obj.sleep(events)
                s = t.stack([t.stack(obj.forecast(items)[1:]) for items in z])
                # Single-item is the reference, regardless of any rounding differences.
                solo = t.stack([t.stack([t.cat(obj.forecast(q)[1:]) for q in batch],dim=1)
                                for batch in z])
                signals.append(solo.numpy())
                single.append((solo != s).sum((1,2,3)).numpy())
                assert obj.turn == 92
            targets.append(obj.person.reply_codes(code[held]).numpy())
        print('Encoded histories',seed,flush=True)
    return dict(signal=pack(np.stack(signals).reshape(5,3,2,2,7,2,96,256)),
                input=pack(np.stack(sensory)),check=np.stack(single),
                targets=pack(np.stack(targets).reshape(5,3,8,256)),sha=sha(FILE))


def score(ev):
    assert ev['sha'].item() == sha(FILE)
    txt, active = strings()
    order = list(txt[0])
    rows = json.loads(FILE.read_text())
    ix = np.array([[order.index(q) for q in row[1:]] for row in rows])
    assert np.array_equal(np.sort(ix.ravel()),np.arange(96))
    sig = unpack(ev['signal'],256)
    target = unpack(ev['targets'],256)
    z = unpack(ev['input'],1024)
    for seed, v in zip(SEEDS,z):
        assert np.array_equal(v,t.stack([project(row,Route(),seed) for row in inputs()]).numpy())
    v = np.empty(sig.shape[:-1])
    for i,j in np.ndindex(5,3):
        x = t.tensor(sig[i,j],dtype=t.float32).reshape(-1,256)
        y = t.tensor(target[i,j],dtype=t.float32)
        v[i,j] = compare(x,normalize(y)).numpy().reshape(v[i,j].shape)
        # A second scoring route uses integer inner products and double norms.
        u = x.numpy().astype('i4')
        w = y.numpy().astype('i4')
        sim = ((u@w.T)/np.maximum(1.e-12, np.linalg.norm(u,axis=-1)[:,None] *
                                  np.linalg.norm(w,axis=-1))).reshape(-1,4,2)
        assert np.allclose(v[i,j].ravel(),(sim[...,0]-sim[...,1]).mean(-1),rtol=0,atol=2.e-6)
    values = v[...,ix]
    labels = np.array([[1,1,-1,-1],[-1,-1,1,1]])[None,None,:,None,None,None,None,:]
    signed = values * labels
    did = signed > 1.e-6
    all_both = did.all(2)
    complete = all_both.all(-1)
    delta = signed.mean((2,-1))
    state = (values>1.e-6).astype('i1')-(values< -1.e-6).astype('i1')
    distractor = state[...,[0,2]] != state[...,[1,3]]
    target_switch = state[...,[0,1]] != state[...,[2,3]]
    result = dict(single_vs_batch_trits=int(ev['check'].sum()), exposed=int(sig.size))
    for subset, ids in [('familiar',slice(12)),('varied',slice(12,24))]:
        selected = txt[2][ix[ids]]
        routed = active[ix[ids]]
        changed1 = selected[:,[0,1]] != selected[:,[2,3]]
        changed2 = selected[:,[0,2]] != selected[:,[1,3]]
        info = dict(active=int(routed.sum()), all_four=int(routed.all(1).sum()),
                    depends_only_on_target=int((changed1.all(1)&~changed2.any(1)&routed.all(1)).sum()),
                    per_topic_routes=routed.sum(-1).tolist())
        for m, name in enumerate(MODES):
            info[name] = {}
            for h, port in enumerate(('B','C')):
                passed = complete[:,:,:,m,h,ids]
                ok = all_both[:,:,:,m,h,ids]
                effect = delta[:,:,:,m,h,ids]
                assert passed.size == 360
                item=dict(eight=int(passed.sum()),topics=passed.sum((0,1,2)).tolist(),
                          relative=int((effect>1.e-6).sum()),ties=int((abs(effect)<=1.e-6).sum()),
                          mean_delta=float(effect.mean()),
                          disturbance=float(distractor[:,:,:,:,m,h,ids].mean()),
                          sensitivity=float(target_switch[:,:,:,:,m,h,ids].mean()))
                for tag,group in [('other_tight',[0,2]),('other_calm',[1,3]),
                                  ('opposing',[1,2]),('same',[0,3])]:
                    item[tag] = int(ok[...,group].all(-1).sum())
                assert item['eight'] <= min(item[k] for k in ('other_tight','other_calm','opposing','same'))
                info[name][port] = item
            print(subset,name,*[(d['eight'],d['opposing'],d['same'],round(d['disturbance'],3))
                               for d in info[name].values()])
        result[subset] = info
        print('Views',subset,info['active'],info['depends_only_on_target'])
    return result


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action',choices=('encode','predict','score'))
    ap.add_argument('--out',type=Path,default=FOLDER)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.action=='encode': encode()
    elif args.action=='predict': save_ev(args.out,'evidence',predict())
    else:
        with np.load(args.out/'evidence.npz') as f:
            save(args.out/'scores.json',score(dict(f)))
