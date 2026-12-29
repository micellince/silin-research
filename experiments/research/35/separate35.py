"""How much can routing *alone* recover? Post-hoc interventions on stored streams."""
import argparse
from pathlib import Path

from two35 import (np, t, SEEDS, DOMAINS, inputs, histories_for, FOLDER as TWO,
                   project, Route, normalize, tri, save, save_ev, ROOT, OUT, digest, compare)
from individual35 import quant
from route35 import Routing, CONFIG
from sleep35 import center

FOLDER=OUT/'separate'
READERS=('live_C','pooled','separate','wrong','repeated','pairs')
KEYS=('history','current','continuous')


def run_trace(seed, code, rows, ask):
    # Fixed true-state transition, independent of query-time predictions.
    c=Routing(CONFIG['linear_ctx'],seed)
    m=t.zeros(1,1,1024)
    k=[]
    r=[]
    for x,y in rows:
        prev=tri(m,c.theta)
        q=code[x][None,None]
        k.append(normalize(c.bind(q,prev))[0,0])
        obs=c.content(code[y][None,None])
        r.append(obs[0,0])
        m=(c.decay*m+c.gain*(.32*q+.14*c.mix(prev)+c.bias))+c.gain*c.expand(obs)
    tests=normalize(c.bind(code[ask],tri(m,c.theta)[0,0]))
    return t.stack(k), t.stack(r), tests, c


def delta(x,y,probe):
    return quant((probe-x.mean(0)) @ (center(x).T @ center(y)))


def pairs(x,y,probe):
    # Match only *past* questions. A test input has no access to its opposite.
    if len(x)<2:
        return t.zeros(len(probe),256),0
    sim=x@x.T
    sim.fill_diagonal_(-2.)
    mate=sim.argmax(1)
    rows=t.arange(len(x))
    i=rows[(mate[mate]==rows) & (rows<mate)]
    j=mate[i]
    if not len(i):
        return t.zeros(len(probe),256),0
    centers=.5*(x[i]+x[j])
    matrix=(x[i]-x[j]).T@(y[i]-y[j])
    return quant((probe-centers.mean(0))@matrix),len(i)


@t.no_grad()
def build():
    frozen=inputs()
    results=[]
    counts=[]
    evidence=[]
    codes=[]
    with np.load(TWO/'evidence.npz') as z:
        streams=z['streams']
        live=z['signals'].reshape(15,2,8,3,32,256)[:,0,:4,2]
    for s,seed in enumerate(SEEDS):
        code=project(frozen, Route(), seed)
        for fold in range(3):
            seq,ids,ask,held=histories_for(seed,fold)
            a=s*3+fold
            assert np.array_equal(seq,streams[a])
            for w,story in enumerate(seq):
                trace,obs,test,c=run_trace(seed,code,story,ask)
                # No answer class or population label in the repeated-code filter.
                _,which,n=t.unique(obs,dim=0,return_inverse=True,return_counts=True)
                repeat=n[which]>=2
                assert np.array_equal(repeat.numpy(),ids>0)
                refs=normalize(c.content(code[held]))
                codes.append(refs.numpy())
                for key,probe in ((trace,test),
                                  (normalize(code[story[:,0]]),normalize(code[ask])),
                                  (frozen[story[:,0]],frozen[ask])):
                    pool=delta(key[ids>0],obs[ids>0],probe)
                    picked=[delta(key[ids==i],obs[ids==i],probe) for i in (1,2)]
                    good=t.cat([picked[0][:16],picked[1][16:]])
                    wrong=t.cat([picked[1][:16],picked[0][16:]])
                    repeated=delta(key[repeat],obs[repeat],probe)
                    assert t.equal(pool,repeated)
                    paired,n_pairs=pairs(key[repeat],obs[repeat],probe)
                    signal=t.stack([t.from_numpy(live[a,w]).float(),pool,good,wrong,repeated,paired])
                    counts.append(n_pairs)
                    results.append(t.stack([compare(v,refs) for v in signal]).numpy())
                    evidence.append(signal.to(t.int8).numpy())
    return dict(raw=np.stack(evidence).reshape(15,4,3,6,32,256),
                probes=np.stack(codes).reshape(15,4,8,256),
                margin=np.stack(results).reshape(15,4,3,6,2,8,2),
                pair_count=np.array(counts).reshape(15,4,3))


def report(ev):
    for line in (ROOT/'separate-plan.sha256').read_text().splitlines():
        sig,rel=line.split('  ',1)
        assert sig == digest(ROOT/rel)
    raw,refs=ev['raw'],ev['probes']
    assert np.isin(raw,(-1,0,1)).all()
    values=raw/np.maximum(np.linalg.norm(raw.astype('f8'),axis=-1,keepdims=True),1.e-12)
    cosine=values@refs[:,:,None,None].astype('f8').swapaxes(-1,-2)
    scores=(cosine[...,::2]-cosine[...,1::2]).mean(-1).reshape(ev['margin'].shape)
    assert np.allclose(scores,ev['margin'],atol=1.e-6,rtol=0)
    assert np.array_equal(raw[:,:,:,1],raw[:,:,:,4])
    # Observed here, not assumed during training. On this particular sample,
    # the learned split reproduces the shared-habit readout on every trit.
    assert np.array_equal(raw[:,:,0,0],raw[:,:,0,1])
    with np.load(TWO/'evidence.npz') as original:
        exact=original['signals'].reshape(15,2,8,3,32,256)[:,0,:4,2]
        assert np.array_equal(raw[:,:,:,0],np.repeat(exact[:,:,None],3,axis=2))
    out={}
    for axis,k in enumerate(KEYS):
        pair=ev['pair_count'][:,:,axis]
        item={'pairs_min':int(pair.min()),'pairs_max':int(pair.max())}
        for j,reader in enumerate(READERS):
            table={}
            for d,domain in enumerate(DOMAINS):
                m=ev['margin'][:,:,axis,j,d].reshape(15,2,2,8,2)
                if d==1: m=m.swapaxes(1,2)
                v=m*np.array([[1,-1],[-1,1]])[None,:,None,None,:]
                valid=(v>1.e-6).all((1,4))
                every=valid.all(1)
                signs=(v>1.e-6).astype('i1')-(v< -1.e-6).astype('i1')
                flips=(signs[:,:,0]!=signs[:,:,1])
                assert flips.size==480 and every.size==120 and valid.size==240
                if k!='history' and reader=='separate':
                    assert not flips.any()
                table[domain]=dict(eight=int(every.sum()),four=int(valid.sum()),
                        relative=int((v.mean((1,4))>1e-6).sum()),flips=int(flips.sum()),
                        per_seed=every.reshape(5,24).sum(1).tolist())
            item[reader]=table
        out[k]=item
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=FOLDER)
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.verify: save_ev(args.out,'evidence',build())
    with np.load(args.out/'evidence.npz',allow_pickle=False) as z:
        data=report(dict(z))
    save(args.out/'scores.json',data)
    for k in KEYS:
        for reader in READERS:
            print(k,reader,[(x['eight'],x['four'],x['flips']) for x in data[k][reader].values()])
