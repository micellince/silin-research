"""Which way does experience shift a response to entirely new situations?

Probe a binary contrast downstream of the frozen predictions. Even the probe
sentences are held out. No candidate is used by the neural predictor.
"""
import argparse,sys,time,hashlib
from corpus35 import (ROOT,OUT,R,Path,json,np,t,SEEDS,entrance,digest,save,pack)
from metrics35 import save_ev
from network35 import project,normalize
from overlap35 import make
SRC=ROOT/'transfer_cues'
DATA=SRC/'cache.npz'
FILES={'cues.json':'63ed0cc58972fc67b69137ac9bc031e4de8af8615244fcfc7a233ab920150d59',
       'answers.json':'a46881b2950b23f75dcf5d991aae1aeced53a07ef1519cc55bb71cda821ff11b'}
TAGS=('delta_dual','delta_pair','delta_half','rls_dual','rls_linear','rls_half',
      'fine_half','fixed_zero')
STAGES=('start','cold','flow32','reverse4','reverse8','reverse16','reverse32','reverse64')
FOLDER=OUT/'inclination'

def text():
    assert {p:digest(SRC/p) for p in FILES}==FILES
    cues,actions=(np.array(json.loads((SRC/f).read_text())) for f in FILES)
    assert cues.shape==(24,3) and actions.shape==(12,2)
    sentences=np.r_[cues[:,1:].flatten(),actions.flatten()]
    assert len(set(sentences))==72
    return sentences

def encode():
    sys.path.insert(0,str(R/'28'))
    from lab import Encoder,CHECKS
    enc=Encoder()
    sentences=text()
    raw=np.stack([enc(k).numpy() for k in sentences])
    save_ev(SRC,'cache',dict(text=sentences,raw=raw,checks=json.dumps(CHECKS)))

def vectors():
    with np.load(DATA) as z:
        assert np.array_equal(z['text'],text())
        raw=t.from_numpy(z['raw'])
        with np.load(ROOT/'frozen.npz') as f: assert z['checks'].item()==f['checks'].item()
    assert raw.shape==(72,512) and t.isfinite(raw).all()
    return raw,entrance(raw)[1]

def data(fold,seed):
    # Folds hold out entire topics and action wordings, not just turns.
    a=np.random.default_rng(35178)
    topics=a.permutation(24).reshape(3,8)
    forms=a.permutation(12).reshape(3,4)
    training=np.arange(3)!=fold
    train=topics[training].flatten()
    versions=np.tile(forms[training].flatten(),2)
    rng=np.random.default_rng(35912+seed+fold*1009)
    rng.shuffle(versions)
    # World 0 and 1 follow opposite global patterns. Worlds 2 and 3 share
    # the same totals but counterbalance both patterns across training topics.
    flipped=rng.permutation(np.arange(16)%2)
    orientation=np.stack((np.zeros(16,int),np.ones(16,int),flipped,1-flipped))
    # Each topic occurs in both conditions; version is held fixed within topic.
    q=(train[:,None]*2+np.arange(2)).flatten()
    r=48+2*versions[None,:,None]+(orientation[:,:,None]^np.arange(2))
    y=r.reshape(4,-1)
    assert np.array_equal(np.sort(y,axis=1),np.tile(np.sort(y[0]),(4,1)))
    assert np.array_equal(y[0]^1,y[1]) and np.array_equal(y[2]^1,y[3])
    order=rng.permutation(len(q))
    rein=np.r_[rng.permutation(len(q)),rng.permutation(len(q))]
    probe=(topics[fold,:,None]*2+np.arange(2)).flatten()
    readout=48+(2*forms[fold,:,None]+np.arange(2)).flatten()
    assert not (set(probe)&set(q)) and not (set(readout)&set(y.flatten()))
    return q[order],y[:,order],probe,readout,rein

def contrast(signal,gold):
    # Each held-out pair votes + for trial, - for consultation. No calibration.
    sim=(normalize(signal)@normalize(gold).T).reshape(4,8,2,4,2)
    return (sim[...,0]-sim[...,1]).mean(-1).numpy()

@t.no_grad()
def run_one(tag,seed,fold,z):
    q,y,probe,held,rein=data(fold,seed)
    model=make(tag,seed,4)
    code=project(z,model.spec,seed)
    assert len(t.unique(code,dim=0))==len(code)
    def write(obj,j,swap,learn=True):
        obj.observe(code[int(q[j])].expand(4,1,-1),code[y[:,j,None]^swap],learn=learn)
    def read(obj,cold=False):
        inp=code[probe].expand(4,-1,-1)
        prior=obj.predict(inp,cold=cold)
        b=obj.c.code(prior.drive)
        # The predictor is already finished. A, B and latent drive are frozen.
        test=obj.c.content(code[held])
        margin=contrast(b,test)
        smooth=contrast(prior.drive,test)
        return margin,smooth,b.to(t.int8).numpy()
    for i in range(32): write(model,i,0)
    results=[read(model),read(model,True)]
    flow=model.clone()
    for i in rein[:32]: write(flow,i,1,False)
    assert t.equal(flow.weights,model.weights) and t.equal(flow.decoder,model.decoder)
    results.append(read(flow))
    for n,i in enumerate(rein,1):
        write(model,i,1)
        if n in (4,8,16,32,64): results.append(read(model))
        if n==32: assert t.equal(model.m,flow.m)
    assert len(results)==len(STAGES)
    return tuple(np.stack(g) for g in zip(*results))

def baselines(raw,seed,fold):
    q,y,probe,_,_=data(fold,seed)
    # Both external references explicitly know which replies belong to each
    # action class. These are supervised benchmarks, never network inputs.
    x=normalize(raw[q])
    p=normalize(raw[probe])
    sim=p@x.T
    signed=t.tensor(1-2*(y%2),dtype=t.float32)
    nn=signed[:,sim.argmax(-1)]
    mean=sim@signed.T/16
    return np.stack((nn.numpy(),mean.T.numpy())).reshape(2,4,8,2)

def count(score):
    # Each side must rank trial and consultation in the prescribed order.
    assert score.shape==(5,3,4,8,2)
    target=np.array([[1,-1],[-1,1]])[:,None,:]
    direct=score[:,:,:2]*target
    noise=score[:,:,2:]*target
    def pair(x):
        return np.mean(x,axis=(2,4))
    pertheme=direct.transpose(0,1,3,2,4).reshape(5,3,8,4)
    def gt(a): return a>1.e-6
    def rate(a): return float(gt(a).mean())
    def quartet(a): return float(gt(a).all((2,4)).mean())
    return dict(four=quartet(direct),opposite=quartet(-direct),
                shuffled_four=quartet(noise),shuffled_opposite=quartet(-noise),
                single=rate(direct),opposite_single=rate(-direct),
                interaction=rate(pair(direct)),reverse_interaction=rate(-pair(direct)),
                shuffled_interaction=rate(pair(noise)),
                effect=float(pair(direct).mean()),shuffled_effect=float(pair(noise).mean()),
                tied=float((abs(direct)<=1.e-6).mean()),
                seeds=gt(pertheme).all(-1).mean((1,2)).tolist(),
                per_topic=gt(pertheme).all(-1).mean(0).tolist())

def simulate(tag,z):
    vals=[run_one(tag,s,k,z) for s in SEEDS for k in range(3)]
    margins,smooth,b=(np.stack(g).reshape(5,3,*g[0].shape) for g in zip(*vals))
    return dict(margin=margins,smooth=smooth,B=pack(b))

def readback(ev,z):
    from corpus35 import unpack
    sig=unpack(ev['B'],256)
    # Rebuild each held-out comparison from just the packed symbols.
    for s,seed in enumerate(SEEDS):
        base=make('delta_dual',seed)
        code=project(z,base.spec,seed)
        for fold in range(3):
            test=base.c.content(code[data(fold,seed)[3]])
            for j in range(len(STAGES)):
                a=contrast(t.from_numpy(sig[s,fold,j]).float(),test)
                assert np.allclose(a,ev['margin'][s,fold,j],rtol=0,atol=1e-7)

def suite(folder,verify=False):
    raw,z=vectors()
    folder.mkdir(exist_ok=True,parents=True)
    report={}
    for tag in TAGS:
        if verify:
            with np.load(folder/(tag+'.npz')) as f: ev=dict(f)
        else:
            ev=simulate(tag,z)
            save_ev(folder,tag,ev)
        readback(ev,z)
        report[tag]={kind:{k:count(ev[kind][:,:,j]) for j,k in enumerate(STAGES)}
                     for kind in ('margin','smooth')}
        r=report[tag]['margin']
        print(tag.ljust(13),*[f'{100*r["start"][k]:.1f}' for k in
              ('single','four','shuffled_four','interaction','shuffled_interaction')],
              'rev',*[round(100*r[k]['opposite'],2) for k in STAGES[3:]],flush=True)
    for kind,k in enumerate(('nearest','centroid')):
        base=np.stack([baselines(raw,seed,f)[kind] for seed in SEEDS for f in range(3)])
        report[k]=count(base.reshape(5,3,4,8,2))
        print(k,report[k]['single'],report[k]['four'],report[k]['interaction'])
    save(folder/'scores.json',report)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('encode','run','audit'))
    ap.add_argument('--out',type=Path,default=FOLDER)
    a=ap.parse_args()
    if a.action=='encode': encode()
    else: suite(a.out,a.action=='audit')
