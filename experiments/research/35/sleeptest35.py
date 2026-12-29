"""Factorial comparison of the global and local displacement ports."""
from joint35 import material,Individual,SEEDS,MODES,Path,t,np,json,OUT,save,save_ev,normalize
from sleep35 import LocalReference,center,quant
from ports35 import Fresh
from network35 import project
from route35 import Route
from corpus35 import unpack
import argparse,tempfile,time

GROUPS=(*MODES[1:],'other_facts','same_vocabulary')
HEADS=('global','local','random','ignore_query','oracle')
FOLDER=OUT/'sleep'

def alt_material(seed,fold,base,novel,group):
    code,stories,questions,readout,_,_=base
    if group in stories: return code,stories[group]
    if group=='other_facts':
        fresh=code.clone()
        fresh[:280]=novel
        return fresh,stories['interleaved']
    assert group=='same_vocabulary'
    # New distractors are deliberately given the same replies and counts
    # as the habit stream. They are unrelated to the two temporal conditions.
    rng=np.random.default_rng(78271+seed+fold)
    distractors=stories['facts'][:,rng.permutation(60)[:32]].copy()
    distractors[:,:,1]=np.sort(stories['habit'][0,:,1])[rng.permutation(32)]
    order=rng.permutation(np.arange(64)%2)
    compound=np.empty((4,64,2),int)
    compound[:,order==0]=distractors
    compound[:,order==1]=stories['habit']
    return code,compound

@t.no_grad()
def run_one(seed,code,stream,questions,readout,check_io):
    person=Individual(seed)
    events=[(code[x],code[y]) for x,y in stream]
    # Save pre-commit keys for the diagnostic reference only. Neither the
    # individual nor its sleep module receives per-event dataset membership.
    keys=[]
    vals=[]
    for x,y in events:
        keys.append(normalize(person.net.predict(x[None,None]).key)[0,0])
        vals.append(person.reply_codes(y)[0])
        person.commit(x,y)
    key=t.stack(keys)
    r=t.stack(vals)
    test=code[questions]
    primary=person.forecast(test)
    shadow=person.clone()
    side=LocalReference.build(person,events)
    assert all(t.equal(v,shadow._state()[k]) for k,v in person._state().items())
    secondary=side.forecast(test)
    assert all(t.equal(x,y) for x,y in zip(primary[:2],secondary[:2]))
    probe=normalize(person.net.predict(test[None]).key)[0]
    _,assigned=side.project(probe)
    # The following uses labels only to interpret the constructed partitions.
    il=torch_bool(stream[:,0]>=280)
    target=key[il]
    oracle=quant((probe-target.mean(0))@(center(target).T@center(r[il])))
    if side.active:
        # Compare each learned partition to the empirical label partition,
        # allowing a global reversal of the two arbitrary signs.
        s=person.relative.cov[0].double()
        right=t.linalg.eigh(s.T@s).eigenvectors[:,-1]
        truth=(center(r.double())@right>0)
        assert int(truth.sum())==side.counts[1]
        agreement=float((truth==il).double().mean())
        chosen=assigned if agreement>=.5 else 1-assigned
        agreement=max(agreement,1-agreement)
        random=np.random.default_rng(35234+seed).permutation(len(key))
        shuffled=truth[random]
        rnd=t.zeros_like(oracle)
        for j in (0,1):
            k=key[shuffled==j]
            v=r[shuffled==j]
            idx=(assigned==j)
            rnd[idx]=quant((probe[idx]-k.mean(0))@(center(k).T@center(v)))
        j=int(np.argmax(side.counts))
        always=quant((probe-side.means[j])@side.scatter[j])
        checks=[agreement,float(chosen[:16].double().mean()),float(chosen[16:].double().mean())]
    else:
        rnd=always=primary.displacement
        checks=[-1.,-1.,-1.]
    refs=normalize(person.reply_codes(code[readout]))
    margin=[]
    for b in (primary.displacement,secondary.displacement,rnd,always,oracle):
        sim=(normalize(b)@refs.T).reshape(2,8,2,4,2)
        margin.append((sim[...,0]-sim[...,1]).mean(-1).numpy())
    if check_io:
        with tempfile.TemporaryDirectory(prefix='silin35-side-') as tmp:
            path=Path(tmp)/'snapshot.npz'
            side.save(path)
            loaded=LocalReference.load(path,shadow)
            assert all(t.equal(x,y) for x,y in zip(secondary,loaded.forecast(test)))
            # Same turn, unrelated history: reject the attachment.
            shadow.net.weights[0,0,0]+=.1
            try: LocalReference.load(path,shadow)
            except ValueError: pass
            else: raise AssertionError('Accepted the wrong person')
            try: LocalReference.build(person,events[1:])
            except ValueError: pass
            else: raise AssertionError('Accepted an incomplete log')
            person.commit(*events[0])
            assert not side.active
            assert all(t.equal(x,y) for x,y in zip(side.forecast(test),person.forecast(test)))
    return np.stack(margin),np.array([float(bool(side.counts)),side.ratio,*checks])

def torch_bool(x):
    return t.from_numpy(x)

def generate():
    started=time.monotonic()
    scores=[]
    groups=[]
    for seed in SEEDS:
        fresh=Fresh().project(seed,1024,True)
        for f in range(3):
            base=material(seed,f)
            for mode in GROUPS:
                code,streams=alt_material(seed,f,base,fresh,mode)
                for j,stream in enumerate(streams):
                    m,g=run_one(seed,code,stream,*base[2:4],check_io=(j==0 and f==0))
                    scores.append(m)
                    groups.append(g)
        print(seed,round(time.monotonic()-started,1),'s',flush=True)
    return dict(margin=np.stack(scores).reshape(5,3,len(GROUPS),2,2,len(HEADS),2,8,2),
                meta=np.stack(groups).reshape(5,3,len(GROUPS),2,2,5))

def measure(ev):
    from joint35 import FOLDER as joint
    with np.load(joint/'evidence.npz') as z:
        assert np.allclose(ev['margin'][:,:,:4,:,:,0],z['effect'][:,:,1:],atol=1.e-6,rtol=0)
    report={}
    for i,mode in enumerate(GROUPS):
        stat=ev['meta'][:,:,i].reshape(-1,5)
        active=stat[:,0]>0
        stats=dict(active=int(active.sum()),ratio=float(stat[:,1].mean()),
                   diagnostic_means=stat[active,2:].mean(0).tolist() if active.any() else None)
        for j,tag in enumerate(HEADS):
            val=ev['margin'][:,:,i,:,:,j]
            signal=val*np.array([[1,-1],[-1,1]])[None,None,:,None,None,None,:]
            ok=signal>1.e-6
            four=ok.all((2,6))
            stats[tag]={k:dict(four=float(four[:,:,:,c].mean()),
                both_facts=float(four[:,:,:,c].all(2).mean()),
                single=float(ok[:,:,:,:,c].mean()),correct_groups=int(four[:,:,:,c].sum()),
                per_seed=four[:,:,:,c].mean((1,2,3)).tolist())
                for c,k in enumerate(('explicit','implicit'))}
        report[mode]=stats
        print(mode,stats['active'],round(stats['ratio'],2),stats['diagnostic_means'])
        for key in ('explicit','implicit'):
            print(key,*[round(100*stats[k][key]['four'],2) for k in HEADS])
    return report

def run(folder,check=False):
    folder.mkdir(exist_ok=True,parents=True)
    if not check: save_ev(folder,'evidence',generate())
    with np.load(folder/'evidence.npz') as f: save(folder/'scores.json',measure(dict(f)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--out',type=Path,default=FOLDER)
    args=p.parse_args()
    run(args.out,args.verify)
