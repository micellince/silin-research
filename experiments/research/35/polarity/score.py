"""Stage 2. Read frozen trits. No test question is sent to a predictor."""
import sys,json
from fixture import DIR,BASE,verify,items,sha,digest
sys.path.insert(0,str(BASE))
from corpus35 import t,np,unpack,SEEDS,save
from network35 import normalize
from individual35 import Individual
from joint35 import material
from metrics35 import save_ev

t.set_num_interop_threads(1)
EPS=1e-6

def margins(sig,targets):
    # Same cosine difference as joint35, averaged across four unseen pairs.
    x=t.tensor(sig,dtype=t.float32)
    sim=(normalize(x)@normalize(targets).T).reshape(2,2,32,4,2)
    out=(sim[...,0]-sim[...,1]).mean(-1).numpy()
    # Audit each cosine independently using signed integers and double norms.
    a=sig.astype('int32')
    b=targets.numpy().astype('int32')
    denom=np.linalg.norm(a,axis=-1)[...,None]*np.linalg.norm(b,axis=-1)
    alt=((a@b.T)/np.maximum(denom,1e-12)).reshape(2,2,32,4,2)
    assert np.allclose((alt[...,0]-alt[...,1]).mean(-1),out,atol=2e-6,rtol=0)
    return out

def measures(raw):
    # seed, fold, habit assignment, fact assignment, topic, target urgency
    assert raw.shape==(5,3,2,2,16,2)
    signed=raw*np.array([[1,-1],[-1,1]])[None,None,:,None,None,:]
    delta=signed.mean((2,5))
    ok=(signed>EPS).all((2,5))
    reverse=(signed< -EPS).all((2,5))
    assert delta.shape==ok.shape==(5,3,2,16)
    assert not (ok & (delta<=EPS)).any()
    assert not (reverse & (delta>=-EPS)).any()
    def row(p):
        d=delta[...,p]
        return dict(n=d.size,relative=int((d>EPS).sum()),tie=int((np.abs(d)<=EPS).sum()),
                    four=int(ok[...,p].sum()),all_reversed=int(reverse[...,p].sum()),
                    mean_delta=float(d.mean()))
    return dict(overall=row(slice(None)),swap_entity=row(slice(8)),swap_time=row(slice(8,16)),
                per_item=[row(i) for i in range(16)])

def main():
    for name,expected in json.loads((DIR/'inputs.json').read_text()).items():
        assert digest(BASE/name)==expected,name
    questions=verify()
    with np.load(DIR/'cache.npz',allow_pickle=False) as z:
        assert np.array_equal(z['text'],questions)
        with np.load(BASE/'frozen.npz',allow_pickle=False) as src:
            assert json.loads(z['checks'].item())==json.loads(src['checks'].item())
    with np.load(DIR/'signals.npz',allow_pickle=False) as z:
        assert np.array_equal(z['seeds'],SEEDS) and list(z['hashes'])==[sha(s.encode()) for s in questions]
        sig={k:unpack(z[k],256) for k in ('B','C')}
        assert z['active'].shape==(5,3,2,2)
        report=dict(active=int(z['active'].sum()),trajectories=60)
    index=np.array([[questions.index(s) for s in pair] for pair in items()])
    assert np.array_equal(np.sort(index.ravel()),np.arange(32))
    values={k:[] for k in sig}
    for i,seed in enumerate(SEEDS):
        # Content codes are fixed by the circuit, independent of learned state.
        reader=Individual(seed)
        for fold in range(3):
            codes,streams,_,held,_,_=material(seed,fold)
            assert len(held)==8 and not set(held)&set(streams['interleaved'].flatten())
            targets=reader.reply_codes(codes[held])
            assert t.unique(targets,dim=0).size(0)==8
            for k in sig:
                m=margins(sig[k][i,fold],targets)
                values[k].append(m[...,index])
    arrays={}
    for k in values:
        arrays[k]=np.stack(values[k]).reshape(5,3,2,2,16,2)
        report[k]=measures(arrays[k])
        print(k,report[k]['overall'],report[k]['swap_entity'],report[k]['swap_time'])
    save_ev(DIR,'margins',arrays)
    save(DIR/'summary.json',report)
    print('Local routes active',report['active'],'of',report['trajectories'])

if __name__=='__main__':
    main()
