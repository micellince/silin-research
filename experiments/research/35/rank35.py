"""Exploratory cause audit. Only the two oracle paths get task membership."""
from joint35 import material,Individual,MODES,TARGET,SEEDS,t,np,Path,OUT,json,save,save_ev
from individual35 import quant
from network35 import normalize,tri
from corpus35 import unpack
import time,argparse
FOLDER=OUT/'rank'
TAGS=('total','without_between','oracle','remove','cap')

@t.no_grad()
def one(code,stream,questions,readout,seed):
    subject=Individual(seed)
    keys=[]
    replies=[]
    for x,y in stream:
        net=subject.net
        actual=code[x].view(1,1,-1)
        key=normalize(net.c.bind(actual,tri(net.m,net.c.theta)))
        keys.append(key[0,0])
        replies.append(net.c.content(code[y]))
        subject.commit(code[x],code[y])
    k,v=t.stack(keys).double(),t.stack(replies).double()
    n=subject.turn
    is_h=stream[:,0]>=280
    assert is_h.sum()==32
    def centered(a):
        return a-a.mean(0)
    def group(mask):
        return centered(k[mask]).T@centered(v[mask])
    h=group(is_h)
    if n==32:
        f=t.zeros_like(h)
        between=t.zeros_like(h)
    else:
        f=group(~is_h)
        dk=k[~is_h].mean(0)-k[is_h].mean(0)
        dr=v[~is_h].mean(0)-v[is_h].mean(0)
        between=dk[:,None]*dr[None,:]*(60*32/92)
    s=subject.relative.cov[0].double()
    check=centered(k).T@centered(v)
    assert (f+h+between-check).abs().max()<1.e-10
    err=float((s-check).abs().max())
    assert err<1.e-5
    # SVD of the live covariance alone. Use the smaller Gram matrix.
    values,vectors=t.linalg.eigh(s.T@s)
    u=vectors[:,-1]
    l1,l2=values[-2:].flip(0).sqrt()
    axis=(s@u)[:,None]*u[None,:]
    alignment=(axis*between).sum()/(l1*between.norm()).clamp_min(1.e-12)
    info=np.array([err,float(l1*l1/s.square().sum()),float(alignment),
                   float(between.square().sum()/s.square().sum()),float(l1/l2)])
    test=code[questions]
    z=normalize(subject.net.predict(test[None]).key)[0]
    offset=z-subject.relative.mu[0]
    scores=[]
    baseline=subject.forecast(test).displacement
    for name in TAGS:
        if name=='total': b=baseline
        elif name=='without_between': b=quant(offset@(s-between).float())
        elif name=='oracle': b=quant((z-k[is_h].mean(0).float())@h.float())
        elif name=='remove': b=quant(offset@(s-axis).float())
        else: b=quant(offset@(s-axis*(1-l2/l1)).float())
        measure=normalize(subject.reply_codes(code[readout]))
        sim=(normalize(b)@measure.T).reshape(2,8,2,4,2)
        scores.append((sim[...,0]-sim[...,1]).mean(-1).numpy())
    return np.stack(scores),info

def simulate():
    margins=[]
    info=[]
    start=time.monotonic()
    for seed in SEEDS:
        for fold in range(3):
            code,streams,questions,readout,_,_=material(seed,fold)
            for mode in MODES[1:]:
                for stream in streams[mode]:
                    m,r=one(code,stream,questions,readout,seed)
                    margins.append(m)
                    info.append(r)
        print(seed,round(time.monotonic()-start,1),'s',flush=True)
    return dict(margin=np.stack(margins).reshape(5,3,4,2,2,5,2,8,2),
                audit=np.stack(info).reshape(5,3,4,2,2,5))

def report(ev):
    with np.load(OUT/'joint/evidence.npz') as f:
        assert np.allclose(ev['margin'][:,:,:,:,:,0],f['effect'][:,:,1:],atol=1e-6,rtol=0)
        address=f['address'][:,:,1:]
    results={}
    for j,mode in enumerate(MODES[1:]):
        aa=ev['audit'][:,:,j].reshape(-1,5)
        stats=dict(maxerr=float(aa[:,0].max()),energy=float(aa[:,1].mean()),
                   cosine=float(aa[:,2].mean()),between_norm_sq=float(aa[:,3].mean()),
                   ratio=float(aa[:,4].mean()))
        sub={'diagnosis':stats}
        for i,name in enumerate((*TAGS,'address')):
            scores=address[:,:,j] if name=='address' else ev['margin'][:,:,j,:,:,i]
            effect=scores*np.array([[1,-1],[-1,1]])[None,None,:,None,None,None,:]
            ok=effect>1.e-6
            four=ok.all((2,-1))
            item={cue:dict(single=float(ok[:,:,:,:,c].mean()),four=float(four[:,:,:,c].mean()),
              joint=float(four[:,:,:,c].all(2).mean())) for c,cue in enumerate(('explicit','implicit'))}
            sub[name]=item
        results[mode]=sub
        print(mode,'energy/cosine',*[round(stats[x],3) for x in ('energy','cosine')])
        for cue in ('explicit','implicit'):
            print(cue,*[round(100*sub[k][cue]['four'],2) for k in (*TAGS,'address')])
    return results

def main(folder,verify=False):
    folder.mkdir(exist_ok=True,parents=True)
    if not verify: save_ev(folder,'evidence',simulate())
    with np.load(folder/'evidence.npz') as f:
        save(folder/'scores.json',report(dict(f)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--out',type=Path,default=FOLDER)
    a=p.parse_args()
    main(a.out,a.verify)
