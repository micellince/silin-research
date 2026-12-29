"""Question-conditioned gain, evaluated before each observation.

No training update, reply code, catalog or deployed default is changed. The
recordings keep integer errors per query for each gain, plus all the signals
needed to re-evaluate a possible *separate* memory gate. To reproduce the raw
predictions, use the same frozen projections and run the whole file again.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import unicodedata
from typing import NamedTuple
from corpus35 import (ROOT, OUT, R, SEEDS, TARGET, np, t, Bank, digest,
                      entrance, texts, tri, save, unpack, pack)
from network35 import normalize
from ports35 import Fresh, material as other_texts
from metrics35 import save_ev
from forecast35 import PHASES, material, Individual, assess


FOLDER = OUT/'confidence'
NOVEL = ROOT/'novel'
CACHE = NOVEL/'frozen.npz'
GAINS = ('known', 'full', 'quarter', 'half', 'coverage', 'amplitude')
GATES = ('coverage', 'amplitude', 'margin', 'questions')
SPLITS = ('first', 'second', 'third')


def check_plan():
    for line in (ROOT/'confidence-plan.sha256').read_text().splitlines():
        expected, path = line.split('  ', 1)
        assert digest(ROOT/path) == expected, path


def third_texts():
    qa = np.array(json.loads((NOVEL/'material.json').read_text()))
    assert qa.shape == (10, 6, 2)
    q, r = qa.reshape(60, 2).T
    def columns(name, n):
        v = np.array([line.split('\t') for line in (NOVEL/name).read_text().splitlines()])
        assert v.shape == (n, 2)
        return v.T.flatten()
    rows = np.r_[q, columns('probes.tsv', 60), columns('unknown.tsv', 20), r]
    assert len(rows) == 280 and all(x.strip() == x and x for x in rows)
    def unique(data):
        return {unicodedata.normalize('NFKC', ''.join(x.split())) for x in data}
    assert len(unique(rows)) == 280
    collision = unique(rows) & unique(np.r_[texts(),other_texts()])
    if collision:
        raise ValueError(f'Verbatim overlap: {sorted(collision)}')
    return rows


def encode():
    sys.path.insert(0, str(R/'28'))
    from lab import Encoder, CHECKS
    enc = Encoder()
    rows = third_texts()
    raw = np.stack([enc(x).numpy() for x in rows])
    save_ev(CACHE.parent, CACHE.stem, dict(raw=raw, texts=rows, checks=json.dumps(CHECKS)))


class Novel(Bank):
    def __init__(self):
        with np.load(CACHE, allow_pickle=False) as z, np.load(ROOT/'frozen.npz') as old:
            assert np.array_equal(z['texts'],third_texts())
            assert json.loads(z['checks'].item()) == json.loads(old['checks'].item())
            assert z['raw'].shape == (280,512)
            self.raw = t.tensor(z['raw'], dtype=t.float32)
        assert (self.raw.norm(dim=1)-1).abs().max() < 1.e-5
        self.narrow, self.wide = entrance(self.raw)


class Forecast(NamedTuple):
    offset: t.Tensor
    state: t.Tensor       # query x gain x trit
    content: t.Tensor
    signals: t.Tensor     # query x 2


@t.no_grad()
def predict(person, x):
    # No phase, no observation and no history ledger available at this point.
    model = person.net
    c = model.c
    p = model.predict(x[None])
    k = normalize(p.key)
    size = (p.drive.square().mean(-1).sqrt()/(.85 * math.sqrt(2/3))).clamp(0,1)
    signal = ((k@model.P)*k).sum(-1)
    coverage = ((1-signal)/.85).clamp(0,1)
    # An empty question has no evidence. The normalized key is then zero.
    coverage = coverage.masked_fill(~(k!=0).any(-1),0.)
    b = c.code(p.drive[0])
    v = c.gain*c.expand(b)
    g = t.stack((t.zeros_like(size), t.ones_like(size),
                 t.full_like(size,.25), t.full_like(size,.5), coverage, size), -1)
    states = tri(p.offset[0,:,None] + g[0,:,:,None]*v[:,None], c.theta)
    assert t.equal(p.A[0], states[:,1])
    return Forecast(p.offset[0],states,b,g[0,:,-2:])


@t.no_grad()
def sample(seed,code,story,truth,reference):
    person = Individual(seed)
    actuals, forecasts, codes, signals, phases = [], [], [], [], []
    def remember(p, target, r, label):
        actuals.append(target)
        forecasts.append(p.state)
        codes.append(t.stack((p.content,r),1))
        signals.append(p.signals)
        phases.extend([label]*len(r))
    for i,j in story:
        x = code[i:i+1]
        p = predict(person,x)
        y = code[j:j+1]
        target,r = assess(person,p.offset,y)
        applied = person.commit(x,y)
        assert t.equal(target,applied['actual'][0])
        remember(p,target,r,int(i>=280))

    before = {k:v.clone() for k,v in person._state().items()}
    queries = []
    for i in range(3):
        x = code[TARGET+60*i]
        p = predict(person,x)
        target,r = assess(person,p.offset,code[220+truth[TARGET]])
        remember(p,target,r,i+2)
        queries.append(x)
    unknown = predict(person,code[180:220])
    queries.append(code[180:220])
    a = t.cat(forecasts)
    obs = t.cat(actuals)
    b = t.cat(codes)
    if reference is not None:
        # The original run stored both signs of every trit. Compare against
        # it *after* the predictions, without tolerances or a new target.
        old, contents, u = reference
        assert np.array_equal(old[:,(0,3,4)],t.cat((a[:,:2],obs[:,None]),1).numpy())
        assert np.array_equal(contents[:,(3,4)],b.numpy())
        assert np.array_equal(u[:,(0,3)],unknown.state[:,:2].numpy())

    # Separate readout. Look at all 60 observed reply candidates only now.
    order = np.random.default_rng(35219+seed).permutation(60)
    book = person.reply_codes(code[220+order])
    estimate = person.match(t.cat((b[92:,0],unknown.content)),book)
    predicted = np.where(estimate.choice.numpy()<0, -1, order[estimate.choice.numpy()])
    observed = np.r_[np.tile(truth[TARGET],3), np.full(40,-1)]
    bank = normalize(code[story[:,0]])
    nearest = (normalize(t.cat(queries))@bank.T).amax(-1)
    assert person.turn == 92 and all(t.equal(v,before[k]) for k,v in person._state().items())
    changed = (unknown.state!=unknown.state[:,:1]).sum(-1)
    n = (a!=obs[:,None]).sum(-1)
    missing = (a[:,:1]!=obs[:,None])
    spoiled = (~missing & (a!=obs[:,None])).sum(-1)
    return dict(error=n.numpy().astype('u2'),damage=spoiled.numpy().astype('u2'),
                changed=changed.numpy().astype('u2'), phase=np.array(phases,'u1'),
                factors=t.cat([*signals,unknown.signals]).numpy(),
                margin=estimate.margin.numpy(), nearest=nearest.numpy(),
                predicted=predicted.astype('i2'), observed=observed.astype('i2'))


def build(bank):
    refs = [None]*60
    if bank is None:
        with np.load(OUT/'forecast/evidence.npz',allow_pickle=False) as z:
            refs = list(zip(unpack(z['state'],1024),unpack(z['content'],256),
                            unpack(z['unknown'],1024)))
    items = []
    for seed in SEEDS:
        for fold in range(3):
            code,streams,_,_,_,truth = material(seed,fold)
            if bank is not None:
                code[:280] = bank.project(seed,1024,True)
            for world,story in enumerate(streams['interleaved']):
                items.append(sample(seed,code,story,truth[world%2],refs[len(items)]))
    return {name:np.stack([x[name] for x in items]) for name in items[0]}


def scores(z):
    f = z['factors']
    assert f.shape==(60,252,2) and np.isfinite(f).all() and f.min()>=0 and f.max()<=1.
    return np.concatenate((f[:,92:], z['margin'][...,None],z['nearest'][...,None]),axis=2)


def thresholds(first):
    good = (first['predicted'][:,80:120]==first['observed'][:,80:120])
    v = scores(first)[:,80:120][good]
    assert v.shape[1] == 4 and len(v)>0
    return dict(n=len(v),cut=dict(zip(GATES,np.quantile(v,.10,axis=0,method='lower').tolist())))


def score(z,calibration):
    assert z['error'].shape == z['damage'].shape == (60,212,6)
    assert z['changed'].shape == (60,40,6) and not z['changed'][:,:,0].any()
    assert z['observed'].shape == z['predicted'].shape == (60,160)
    observed, predicted = z['observed'],z['predicted']
    assert (observed[:,120:]==-1).all() and (observed[:,:120]>=0).all()
    assert np.array_equal(observed[:,:120],np.tile(observed[:,:40],(1,3)))
    assert np.all((predicted>=-1)&(predicted<60))
    features = scores(z)
    winners = {'base':predicted>=0}
    for j,name in enumerate(GATES):
        winners[name] = winners['base'] & (features[:,:,j]>=calibration['cut'][name])

    tables, gate = {},{}
    for i,name in enumerate(PHASES):
        n = (60,32,40,40,40,20,20)[i]
        phase = {}
        if i<5:
            mask = z['phase']==i
            assert np.all(mask.sum(1)==n)
            counts = z['error'][mask].astype('i4')
            hurt = z['damage'][mask].astype('i4')
            recovery = counts[:,:1]-counts+hurt
            assert not hurt[:,0].any()
            assert np.all((0<=recovery)&(recovery<=counts[:,:1]))
            assert np.all((0<=hurt)&(hurt<=1024-counts[:,:1]))
            key = 'error'
        else:
            counts = z['changed'][:,(i-5)*n:(i-4)*n].reshape(-1,6)
            key = 'movement'
        assert len(counts)==60*n and counts.max()<=1024
        for j,g in enumerate(GAINS):
            v = counts[:,j]
            entry = {key:float(v.mean()/1024),'cells':int(v.sum()),'total':int(len(v)*1024),
                     'by_seed':(v.reshape(5,-1).mean(1)/1024).tolist()}
            if i<5:
                entry.update(recovered=int(recovery[:,j].sum()),damaged=int(hurt[:,j].sum()))
            phase[g] = entry
        tables[name] = phase
        if i<2:
            continue
        start = (0,40,80,120,140)[i-2]
        sl = np.s_[:,start:start+n]
        good = observed[sl]==predicted[sl]
        gate[name] = {}
        for rule,take in winners.items():
            yes = take[sl]
            correct = int((yes&good).sum())
            wrong = int((yes&~good).sum())
            assert correct+wrong<=60*n and (i<5 or correct==0)
            gate[name][rule] = dict(correct=correct,wrong=wrong,abstain=int((~yes).sum()),
                                     n=60*n,by_seed_wrong=(yes&~good).reshape(5,-1).sum(1).tolist(),
                                     by_seed_correct=(yes&good).reshape(5,-1).sum(1).tolist())
    return dict(forecast=tables,memory=gate)


def run(dest,verify=False):
    check_plan()
    dest.mkdir(parents=True,exist_ok=True)
    report = {}
    for s, klass in zip(SPLITS, (None,Fresh,Novel)):
        bank = klass() if klass else None
        if not verify:
            save_ev(dest,s,build(bank))
        with np.load(dest/(s+'.npz'),allow_pickle=False) as data:
            z = dict(data)
        if s=='first':
            report['calibration'] = thresholds(z)
        row = report[s] = score(z,report['calibration'])
        print(s,'A',list(GAINS),flush=True)
        for name,table in row['forecast'].items():
            print(name,*[round(100*v.get('error',v.get('movement')),2) for v in table.values()])
        for name in ('casual','near_unknown','far_unknown'):
            print(name,'accepted correct/wrong',
                  *[f"{k} {v['correct']}/{v['wrong']}" for k,v in row['memory'][name].items()],flush=True)
    save(dest/'scores.json',report)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=FOLDER)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--encode',action='store_true',help='Only prepare new fixture, local BGE required')
    args = parser.parse_args()
    if not __debug__: raise RuntimeError('Run without -O')
    if args.encode: encode()
    else: run(args.out,args.verify)
