"""Frozen context experiment, deterministic, CPU only. No human conversation."""
from pathlib import Path
import argparse, sys, hashlib, json
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from corpus35 import Bank, entrance, np, t, SEEDS
from route35 import build

TAGS = ('dual','pair','half','all_ctx','untrained')
TRAIN = ('direct','gap')
PROBES = ('raw','near','casual','gap_raw','gap_near','gap_casual','cold','empty','blind')
ASK = np.arange(60).reshape(10,6)[:,[1,3]].flatten()
OPEN, FILL_Q, FILL_A = 280,290,291


def design(seed):
    # Orientation of the answer and order of the cue are jointly balanced.
    rng = np.random.default_rng(seed+88215)
    bits = rng.permutation(np.arange(20)//5)
    seq = np.r_[rng.permutation(20), rng.permutation(20)]
    rows = np.empty((2,2,40,3),int)
    for order, world in np.ndindex(2,2):
        cue = (bits[seq]//2) ^ order ^ (np.arange(40)//20)
        answer = ASK[seq] + (cue ^ (bits[seq]%2) ^ world)
        rows[order, world] = np.column_stack((ASK[seq],cue,answer))
    return rows, np.random.default_rng(seed+88519).permutation(60)


def cues(contrast, form):
    return np.array([281,282+contrast])+3*form


def inputs():
    bank = Bank()
    with np.load(ROOT/'cues.npz') as z:
        _,extra = entrance(t.from_numpy(z['raw']))
    bank.wide = t.cat((bank.wide, extra))
    return bank


def train(tag, mode, seed, code, rows, contrast):
    net = build(tag, seed, batch=4)
    def push(x,y):
        net.observe(code[x].expand(4,1,-1),code[y].expand(4,1,-1),learn=tag!='untrained')
    for step in rows.reshape(4,40,3).transpose(1,2,0):
        question, cue, answer = step
        net.m.zero_()
        if mode!='empty': push(OPEN, cues(contrast,0)[cue,None])
        if mode=='gap': push(FILL_Q,FILL_A)
        push(question[:,None],220+answer[:,None])
    return net


def probe(net, code, contrast, perm):
    # The archive is constructed only after the training episodes are complete.
    keys = net.c.content(code[220+perm])
    seq = net.turn
    snapshots = [net.weights.clone(),net.decoder.clone()]
    scores, changes = [], []
    for case in PROBES:
        trial = []
        for cue in range(2):
            net.turn = seq
            net.m.zero_()
            def prefix(x,y):
                net.observe(code[x].expand(4,1,-1),code[y].expand(4,1,-1),learn=False)
            form = {'near':1,'casual':2}.get(case.split('_')[-1],0)
            if case!='empty': prefix(OPEN,int(cues(contrast,form)[cue]))
            if case.startswith('gap_'): prefix(FILL_Q,FILL_A)
            question = code[ASK if case!='blind' else ASK*0].expand(4,-1,-1)
            out = net.ask(question,keys,cold=case=='cold')
            trial.append((out.scores[...,np.argsort(perm)].numpy(),out.A,out.B))
        # Candidate columns restored to original order only after the query.
        scores.append(np.stack([x[0] for x in trial],axis=1).reshape(2,2,2,20,60))
        changes.append(np.stack([(trial[0][j]!=trial[1][j]).sum(-1).numpy()
                                 for j in (1,2)],-1).reshape(2,2,20,2))
    assert t.equal(net.weights,snapshots[0]) and t.equal(net.decoder,snapshots[1])
    assert np.array_equal(scores[6],scores[7])
    return np.stack(scores), np.stack(changes).astype('i2')


def explicit(code, rows, contrast, train_gap, last):
    # A retrieved episode has its own committed reply. No answer text at lookup.
    z = t.nn.functional.normalize(code,dim=-1).numpy()
    out = np.full((len(PROBES),2,2,2,20,60),-2.,'f')
    for order,world in np.ndindex(2,2):
        x,slot,r = rows[order,world].T
        stored = cues(contrast,0)[slot]
        if last and train_gap: stored = stored*0+FILL_A
        for k,case in enumerate(PROBES):
            form = {'near':1,'casual':2}.get(case.split('_')[-1],0)
            question = ASK if case!='blind' else ASK*0
            for c,observed in enumerate(cues(contrast,form)):
                if last and case.startswith('gap_'): observed = FILL_A
                s = z[question] @ z[x].T
                if case not in ('cold','empty'): s += z[observed] @ z[stored].T
                out[k,order,world,c][:,r] = s/2
    return out


def store(path, arrays):
    for x in arrays.values():
        if np.asarray(x).dtype.kind=='f': assert np.isfinite(x).all()
    if path.exists():
        with np.load(path) as z:
            assert set(z.files) == set(arrays)
            for k,x in arrays.items(): assert np.array_equal(z[k],x),(path,k)
    else:
        with path.open('xb') as f: np.savez_compressed(f,**arrays)


@t.no_grad()
def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    bank = inputs()
    traces = [design(s) for s in SEEDS]
    codes = [bank.project(s,1024,wide=True) for s in SEEDS]
    assert all(t.unique(z,dim=0).shape[0]==292 for z in codes)
    store(dest/'fixture.npz',dict(seeds=SEEDS, probes=PROBES, ask=ASK,
        rows=np.stack([x[0] for x in traces]), perm=np.stack([x[1] for x in traces]),
        cue_codes=np.stack([x[280:].numpy() for x in codes]).astype('i1')))
    for tag in (*TAGS,'dual_empty','first','last'):
        modes = ('empty',) if tag=='dual_empty' else TRAIN
        records = {}
        for mode in modes:
            scores, changes = [], []
            for code,seed,(rows,perm) in zip(codes,SEEDS,traces):
                for a in (0,1):
                    if tag in ('first','last'):
                        scores.append(explicit(code,rows,a,mode=='gap',tag=='last'))
                    else:
                        net = train(tag.split('_empty')[0],mode,seed,code,rows,a)
                        s,d = probe(net,code,a,perm)
                        scores.append(s)
                        changes.append(d)
            records[mode] = np.stack(scores).reshape(5,2,-1,2,2,2,20,60)
            if changes: records[mode+'_delta'] = np.stack(changes).reshape(5,2,-1,2,2,20,2)
        store(dest/(tag+'.npz'), records)
        print(tag, 'checked', flush=True)
    files = [ROOT/x for x in ('PLAN.md','prepare.py','cues.npz','experiment.py')]
    files += [ROOT.parent/x for x in ('frozen.npz','corpus35.py','route35.py','network35.py')]
    files += [ROOT.parents[1]/'30/results/projection.pt']
    manifest = {str(x.relative_to(ROOT.parents[1])):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
    store(dest/'sources.npz',dict(sha256=json.dumps(manifest,sort_keys=True)))


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=ROOT/'evidence')
    run(cli.parse_args().out)
