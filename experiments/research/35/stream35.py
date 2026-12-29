"""Audit continuous updates and compare fresh sleep with retention and relearning."""
import argparse,tempfile,time
from continuing35 import Continuing
from sleep35 import LocalReference,replay,center
from joint35 import material,SEEDS,np,t,Path,OUT,save,save_ev,normalize
from individual35 import quant

FOLDER=OUT/'stream'
STEPS=(0,32,64)
READS=('global','frozen','rolling','resleep')

def margin(z,ref):
    a=(normalize(z)@ref.T).reshape(2,8,2,4,2)
    return (a[...,0]-a[...,1]).mean(-1).numpy()

def identity(a,b):
    assert a.turn==b.turn and a.prepared==b.prepared
    assert a.active==b.active
    for k,v in {**a.person._state(),**a.readouts}.items():
        assert t.equal(v,{**b.person._state(),**b.readouts}[k]),k

def compare(net,log):
    k,r=replay(net.person,log)
    h=net.readouts
    sel=((r.double()-h['origin_r'])@h['right']>0).long()
    assert t.bincount(sel,minlength=2).tolist()==h['counts'].tolist()
    errs=[]
    for i in (0,1):
        x=k[sel==i].double()
        v=r[sel==i].double()
        check=center(x).T@center(v)
        errs.append(float((check-h['scatter'][i].double()).abs().max()))
        assert t.allclose(x.mean(0),h['means'][i].double(),rtol=0,atol=2.e-6)
        assert t.allclose(v.mean(0),h['targets'][i].double(),rtol=0,atol=2.e-6)
    assert max(errs)<1.e-5,errs
    return max(errs)

@t.no_grad()
def one(seed,code,sequence,training,questions,answers,io):
    init=Continuing(seed)
    log=[(code[x],code[y]) for x,y in sequence]
    if io:
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'empty.npz'
            init.save(f)
            identity(init,Continuing.load(f))
    for q,r in log: init.commit(q,r)
    assert init.sleep(log)
    # Use the original local maps with the current individual's changing keys.
    head=init.readouts
    fixed={k:v.clone() for k,v in head.items()}
    ask=code[questions]
    ref=normalize(init.person.reply_codes(code[answers]))
    rows=[]
    error=0.
    for flip in (False,True):
        from copy import deepcopy
        net=deepcopy(init)
        ledger=log.copy()
        shadow=None
        if io:
            with tempfile.TemporaryDirectory() as td:
                f=Path(td)/'state.npz'
                net.save(f)
                shadow=Continuing.load(f)
                identity(net,shadow)
                with np.load(f) as zz: d=dict(zz)
                d['counts'][0]+=1
                np.savez(f,**d)
                try: Continuing.load(f)
                except ValueError: pass
                else: raise AssertionError('Invalid counts were accepted')
        for n in range(65):
            if n:
                x,y=training[(n-1)%32]
                y=int(y)^int(flip)
                event=(code[x],code[y])
                net.commit(*event)
                ledger.append(event)
                if shadow is not None: shadow.commit(*event)
            if n not in STEPS: continue
            if shadow is not None: identity(net,shadow)
            error=max(error,compare(net,ledger))
            plain=net.person.forecast(ask)
            rolling=net.forecast(ask)
            side=LocalReference.build(net.person,ledger)
            fresh=side.forecast(ask)
            assert all(t.equal(x,y) and t.equal(x,z)
                       for x,y,z in zip(plain[:2],rolling[:2],fresh[:2]))
            key=normalize(net.person.net.predict(ask[None]).key)[0]
            idx=(((key-fixed['origin_k'])@fixed['left'])>0).long()
            frozen=t.empty_like(rolling.displacement)
            for i in (0,1):
                sel=idx==i
                frozen[sel]=quant((key[sel]-fixed['means'][i])@fixed['scatter'][i])
            if n==0:
                assert t.equal(fresh.displacement,rolling.displacement) and t.equal(frozen,rolling.displacement)
            scores=[margin(y,ref) for y in (plain.displacement,frozen,rolling.displacement,fresh.displacement)]
            rows.append((np.stack(scores),side.active))
    return (np.stack([s for s,a in rows]).reshape(2,3,4,2,8,2),
            np.array([a for s,a in rows]).reshape(2,3),error)

def simulate():
    start=time.monotonic()
    data=[]
    for seed in SEEDS:
        for fold in range(3):
            code,streams,questions,answers,_,_=material(seed,fold)
            for j in range(4):
                data.append(one(seed,code,streams['interleaved'][j],streams['habit'][j],
                                questions,answers,fold==0 and j==0))
        print(seed,round(time.monotonic()-start,1),flush=True)
    a,b,c=zip(*data)
    return dict(margin=np.stack(a).reshape(5,3,2,2,2,3,4,2,8,2),
                active=np.stack(b).reshape(5,3,2,2,2,3),error=np.array(c))

def summary(ev):
    x=ev['margin']
    assert np.array_equal(x[:,:,:,:,0,0],x[:,:,:,:,1,0])
    with np.load(OUT/'sleep/evidence.npz') as f:
        assert np.allclose(x[:,:,:,:,0,0,2],f['margin'][:,:,3,:,:,1],atol=1e-6,rtol=0)
    align=x*np.array([[1,-1],[-1,1]])[None,None,:,None,None,None,None,None,None,:]
    original=(align>1e-6).all((2,-1))
    opposite=(align< -1e-6).all((2,-1))
    report=dict(max_error=float(ev['error'].max()),active=ev['active'].sum((0,1,2,3)).tolist())
    for p,label in enumerate(('same','flip')):
        block={}
        for i,n in enumerate(STEPS):
            step={}
            for j,name in enumerate(READS):
                old=original[:,:,:,p,0,j]
                a=original[:,:,:,p,i,j]
                b=opposite[:,:,:,p,i,j]
                step[name]={k:dict(initial=int(old[:,:,:,c].sum()),original=int(a[:,:,:,c].sum()),
                           reversed=int(b[:,:,:,c].sum()),retained=int((old&a)[:,:,:,c].sum()),
                           converted=int((old&b)[:,:,:,c].sum()))
                           for c,k in enumerate(('explicit','implicit'))}
            block[str(n)]=step
            print(label,n,*[(name,row['explicit']['original'],row['explicit']['reversed'],
                            row['explicit']['converted']) for name,row in step.items()])
        report[label]=block
    return report

def main(folder,verify):
    folder.mkdir(exist_ok=True,parents=True)
    if not verify: save_ev(folder,'evidence',simulate())
    with np.load(folder/'evidence.npz') as z: save(folder/'scores.json',summary(dict(z)))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=FOLDER)
    ap.add_argument('--verify',action='store_true')
    p=ap.parse_args()
    main(p.out,p.verify)
