"""Two habits with an identical response vocabulary, held-out action probes.

All four worlds start identically. Only the pairing of real replies changes.
The source, domain, topic, intended response and test anchors never reach the
learner. All probes start from the same final state, without another update.
"""
import argparse
from pathlib import Path
import sys

from corpus35 import ROOT, R, OUT, SEEDS, t, np, json, digest, save, entrance, Bank, histories
from inclination35 import data, vectors
from metrics35 import save_ev
from network35 import project, normalize, tri
from route35 import Route
from state35 import subject, carry
from sleep35 import LocalReference
from walk35 import compare

NEW = ROOT/'reversibility_cues'
FOLDER = OUT/'two'
KINDS = ('live', 'flat1024')
PORTS = ('B','C_before','C_after')
DOMAINS = ('time','reversibility')


def new_text():
    for line in (ROOT/'two-plan.sha256').read_text().splitlines():
        h, path = line.split('  ',1)
        assert h == digest(ROOT/path)
    source = NEW/'cues.json'
    assert digest(source) in (NEW/'SHA256SUMS').read_text()
    rows = np.asarray(json.loads(source.read_text()))
    assert rows.shape == (24,3) and len(set(rows[:,0])) == 24
    text = rows[:,1:].reshape(-1)
    assert len(set(text)) == 48 and all(str(w).strip() for w in text)
    return text


def encode():
    sys.path.insert(0,str(R/'28'))
    from lab import Encoder, CHECKS
    fn = Encoder()
    words = new_text()
    save_ev(NEW,'cache',dict(text=words,raw=np.stack([fn(s).numpy() for s in words]),
                             checks=json.dumps(CHECKS)))


def inputs():
    with np.load(NEW/'cache.npz',allow_pickle=False) as f, np.load(ROOT/'frozen.npz') as old:
        assert np.array_equal(f['text'],new_text())
        assert f['checks'].item() == old['checks'].item()
        x = t.tensor(f['raw'])
    assert x.shape == (48,512) and t.isfinite(x).all()
    return t.cat((Bank().wide, vectors()[1], entrance(x)[1]))


def histories_for(seed, fold):
    q, reply, probe, held, _ = data(fold, seed)
    rng = np.random.default_rng(seed+fold*1087+359233)
    # Identical use of each action wording in both domains. The second stream
    # and the interleaving are shuffled independently of both assignments.
    order = rng.permutation(len(q))
    ids = rng.permutation(np.repeat([0,1,2],[60,32,32]))
    facts = histories(seed)[0][0].copy()
    facts[:,1] += 220
    version = []
    for a,b in np.ndindex(2,2):
        time = np.stack([280+q,280+reply[a]], axis=1)
        other = np.stack([352+q,280+reply[b]], axis=1)[order]
        rows = [iter(facts),iter(time),iter(other)]
        version.append(np.stack([next(rows[int(i)]) for i in ids]))
    streams = np.stack(version)
    ask = np.r_[280+probe,352+probe]
    anchors = 280+held
    assert np.all(streams[:,:,0] == streams[0,:,0])
    assert np.all(np.sort(streams[:,:,1]) == np.sort(streams[0,:,1]))
    assert not (set(ask) & set(streams[:,:,0].flatten()))
    assert not (set(anchors) & set(streams[:,:,1].flatten()))
    # The two training populations differ only at the specified positions.
    assert np.array_equal(streams[0,:,1]!=streams[1,:,1],ids==2)
    assert np.array_equal(streams[0,:,1]!=streams[2,:,1],ids==1)
    return streams, ids, ask, anchors


def run_person(seed, kind, code, rows, questions, anchors):
    individual = subject(seed, kind)
    c = individual.net.c
    keys, replies = [], []
    for i, j in rows:
        x, y = code[i], code[j]
        keys.append(normalize(c.bind(x, tri(individual.net.m, c.theta)[0,0])))
        replies.append(individual.reply_codes(y)[0])
        individual.commit(x,y)
        carry(individual.net,kind)
    assert individual.turn in (92,124)
    readout, _ = LocalReference._fit(individual, t.stack(keys), t.stack(replies))
    first, last = individual.forecast(code[questions]), readout.forecast(code[questions])
    assert all(t.equal(i,j) for i,j in zip(first[:2],last[:2]))
    signals = t.stack((first.contribution,first.displacement,last.displacement))
    refs = normalize(individual.reply_codes(code[anchors]))
    scores = t.stack([compare(s,refs) for s in signals])
    return signals.to(t.int8).numpy(),refs.numpy(),scores.numpy(),int(readout.active)


@t.no_grad()
def build():
    z = inputs()
    output = []
    source = []
    for seed in SEEDS:
        code = project(z, Route(), seed)
        assert t.unique(code, dim=0).size(0) == len(z)
        for fold in range(3):
            allrows, ids, ask, refs = histories_for(seed, fold)
            # First four are joint, then two time-only, two reversibility-only.
            single = [allrows[w,ids!=other] for w,other in ((0,2),(2,2),(0,1),(1,1))]
            for k in KINDS:
                a = [run_person(seed,k,code,story,ask,refs) for story in [*allrows,*single]]
                assert all(np.array_equal(row[1],a[0][1]) for row in a)
                output.append(tuple(np.stack(field) for field in zip(*a)))
            source.append(allrows)
        print('two habits',seed,flush=True)
    signals, refs, margin, active = map(np.stack,zip(*output))
    return dict(signals=signals,refs=refs[:,0],margin=margin,active=active,
                streams=np.stack(source))


def condition(joint, single):
    # joint [15,2 relevant,2 irrelevant,8 topics,2 conditions]
    target = np.array([[1,-1],[-1,1]])
    sj = joint*target[None,:,None,None,:]
    ss = single*target[None,:,None,:]
    eight = (sj>1.e-6).all((1,2,4))
    four = (sj>1.e-6).all((1,4))
    solo = (ss>1.e-6).all((1,3))
    assert eight.shape == solo.shape == (15,8)
    assert np.array_equal(eight, four.all(1))
    sign = (sj>1.e-6).astype('i1') - (sj< -1.e-6).astype('i1')
    return dict(alone_four=int(solo.sum()),joint_four=int(four.sum()),
                joint_eight=int(eight.sum()),both=int((solo & eight).sum()),
                sign_changes=int((sign[:,:,0] != sign[:,:,1]).sum()),
                relative=int((sj.mean((1,4))>1.e-6).sum()),
                all_by_seed=eight.reshape(5,24).sum(1).tolist(),
                all_by_topic=eight.reshape(5,24).sum(0).tolist())


def measure(ev):
    # Recompute every comparison from individual stored -1/0/1 responses.
    signals, refs = ev['signals'], ev['refs']
    assert signals.shape==(30,8,3,32,256) and np.isin(signals,(-1,0,1)).all()
    n = np.linalg.norm(signals.astype('f8'),axis=-1,keepdims=True)
    cosine = (signals/np.maximum(n,1.e-12)) @ refs.astype('f8')[:,None,None].swapaxes(-1,-2)
    rebuilt = (cosine[...,::2]-cosine[...,1::2]).mean(-1)
    assert np.allclose(rebuilt, ev['margin'],rtol=0,atol=1.e-6)
    assert np.array_equal(np.sign(rebuilt)* (np.abs(rebuilt)>1.e-6),
                          np.sign(ev['margin'])*(np.abs(ev['margin'])>1.e-6))
    assert np.array_equal(ev['streams'],np.stack([histories_for(seed,fold)[0]
                          for seed in SEEDS for fold in range(3)]))
    scores = ev['margin'].reshape(15,2,8,3,2,8,2)
    out = {}
    for i,kind in enumerate(KINDS):
        stat = ev['active'].reshape(15,2,8)[:,i]
        record = dict(active_joint=int(stat[:,:4].sum()),active_single=int(stat[:,4:].sum()))
        for h,port in enumerate(PORTS):
            record[port] = {}
            for d,domain in enumerate(DOMAINS):
                m = scores[:,i,:,h,d]
                joint = m[:,:4].reshape(15,2,2,8,2)
                if d==1: joint=joint.swapaxes(1,2)
                solo = m[:,4+2*d:6+2*d]
                record[port][domain]=condition(joint,solo)
        out[kind] = record
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=FOLDER)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--encode',action='store_true')
    args=p.parse_args()
    if args.encode:
        encode()
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        if not args.verify: save_ev(args.out,'evidence',build())
        with np.load(args.out/'evidence.npz',allow_pickle=False) as ev:
            report=measure(dict(ev))
        save(args.out/'scores.json',report)
        for k in KINDS:
            for h in PORTS:
                for d in DOMAINS:
                    r=report[k][h][d]
                    print(k,h,d,r['alone_four'],r['joint_four'],r['joint_eight'],
                          r['sign_changes'],r['relative'])
