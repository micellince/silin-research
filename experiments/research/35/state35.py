"""What did the analog state buy across real commits? Synthetic, no task labels."""
import argparse
import time
from dataclasses import replace

from individual35 import Individual
from joint35 import material, SEEDS, OUT, Path, save_ev, save, t, np, normalize, TARGET
from ports35 import Fresh
from route35 import CONFIG, Routing, tri
from sleep35 import LocalReference
from walk35 import compare

FOLDER = OUT/'state'
MODES = ('live', 'ternary', 'no_edges', 'uniform', 'flat768', 'flat1024')
READS = ('end', 'pause1', 'pause8', 'clear')


def subject(seed, kind):
    obj = Individual(seed)
    spec = CONFIG['linear_ctx']
    if kind == 'uniform': spec = replace(spec, spread=0.)
    if kind == 'no_edges': spec = replace(spec, sparse=False)
    if kind == 'flat1024': spec = replace(spec, context=0)
    # Everything else matched, including the response codebook and all initial
    # random permutations. The 768/1024 versions do not carry m across events.
    obj.net.c = Routing(spec, seed)
    obj.net.spec = spec
    return obj


def carry(net, kind):
    if kind == 'ternary':
        net.m = tri(net.m, net.c.theta)
    if kind.startswith('flat'):
        net.m.zero_()


@t.no_grad()
def one(seed, kind, code, story, questions, readout, interruptions):
    s = subject(seed, kind)
    c = s.net.c
    keys, replies = [], []
    for x, y in story:
        keys.append(normalize(c.bind(code[x], tri(s.net.m, c.theta)[0,0])))
        replies.append(s.reply_codes(code[y])[0])
        s.commit(code[x], code[y])
        carry(s.net, kind)
    k, r = t.stack(keys), t.stack(replies)
    assert t.allclose(k.mean(0), s.relative.mu[0,0], rtol=0, atol=2.e-6)
    assert t.allclose((k-k.mean(0)).T@(r-r.mean(0)), s.relative.cov[0],
                      rtol=2.e-5, atol=2.e-5)
    local, _ = LocalReference._fit(s, k, r)
    probes = code[np.r_[TARGET+120, questions, 180+np.arange(40)]]
    reference = normalize(s.reply_codes(code[readout]))
    perm = np.random.default_rng(35219+seed).permutation(60)
    memory = s.reply_codes(code[220+perm])

    def measure():
        snap = local.forecast(probes)
        result = s.match(snap.contribution, memory)
        lead = perm[result.scores[:40].argmax(-1).numpy()]
        rank = np.where(result.margin[:40].numpy() > 1.e-6, lead, -1)
        contrast = t.stack([compare(signal[40:72], reference) for signal in snap[1:]])
        return rank.astype('i2'), contrast.numpy().reshape(2, 2, 8, 2)

    # Passive events flow through m only. They are neither training examples
    # nor added to the person's ledger. Restore the same checkpoint on exit.
    initial = s.net.m
    results = [measure()]
    for i in range(8):
        offset = s.net.predict(interruptions[i][None,None]).offset
        seen = c.content(interruptions[220+i][None,None])
        s.net.m = offset+c.gain*c.expand(seen)
        carry(s.net, kind)
        if i in (0,7): results.append(measure())
    s.net.m = t.zeros_like(initial)
    results.append(measure())
    s.net.m = initial
    assert s.turn == 92
    hits, margins = zip(*results)
    return np.stack(hits), np.stack(margins), np.array(local.active)


def simulate():
    start = time.monotonic()
    records, labels = [], []
    other = Fresh()
    for seed in SEEDS:
        interrupts = other.project(seed, 1024, True)
        for fold in range(3):
            code, streams, questions, readout, _, gold = material(seed, fold)
            for kind in MODES:
                for story in streams['interleaved']:
                    records.append(one(seed, kind, code, story, questions, readout, interrupts))
            labels.append(gold[:,TARGET])
        print(seed, round(time.monotonic()-start,1), flush=True)
    output = dict(gold=np.stack(labels).reshape(5,3,2,40))
    for key, x in zip(('index','margin','active'), zip(*records)):
        output[key] = np.stack(x).reshape(5,3,len(MODES),2,2,*x[0].shape)
    return output


def report(ev):
    # Reconstruct the reference conditions before interpreting the ablations.
    with np.load(OUT/'joint/evidence.npz') as f:
        assert np.array_equal(ev['index'][:,:,0,:,:,0], f['old'][:,:,4])
        assert np.allclose(ev['margin'][:,:,0,:,:,0,0], f['address'][:,:,4], atol=1.e-6, rtol=0)
    with np.load(OUT/'sleep/evidence.npz') as f:
        assert np.allclose(ev['margin'][:,:,0,:,:,0,1], f['margin'][:,:,3,:,:,1], atol=1.e-6, rtol=0)
    answer = {}
    for j, tag in enumerate(MODES):
        hit = ev['index'][:,:,j]
        val = ev['margin'][:,:,j]
        sign = (val > 1.e-6).astype('i1') - (val < -1.e-6).astype('i1')
        paired = (hit == ev['gold'][:,:,None,:,None,:]).all(3)
        gold = np.array([[1,-1],[-1,1]])[None,None,:,None,None,None,None,None,:]
        success = (sign == gold).all((2,-1))
        change = sign != sign[:,:,:,:,:1]
        if tag.startswith('flat'):
            assert not change.any() and np.array_equal(hit, np.broadcast_to(hit[:,:,:,:,:1],hit.shape))
        info = dict(active=int(ev['active'][:,:,j].sum()))
        for i, label in enumerate(READS):
            r = dict(facts=float(paired[:,:,:,i].mean()),
                     fact_changes=float((hit[:,:,:,:,i]!=hit[:,:,:,:,0]).mean()))
            for h, port in enumerate(('B','C')):
                r[port] = {}
                for d, kind in enumerate(('explicit','implicit')):
                    passed = success[:,:,:,i,h,d]
                    initial = success[:,:,:,0,h,d]
                    r[port][kind] = dict(four=int(passed.sum()), retained=int((passed&initial).sum()),
                                         changes=int(change[:,:,:,:,i,h,d].sum()))
            info[label] = r
        answer[tag] = info
        print(tag, info['active'], round(info['end']['facts'],3),
              *[(info[u]['C']['explicit']['four'], info[u]['C']['explicit']['changes']) for u in READS])
    return answer


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=FOLDER)
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if not a.verify: save_ev(a.out,'evidence',simulate())
    with np.load(a.out/'evidence.npz') as f:
        save(a.out/'scores.json',report(dict(f)))
