"""Compare whole-map observations, fixed-width observations and randomness controls."""
from box33 import OUT,SIZES,write,tri,t,np,json,digest
from run33 import lock
from audit33 import audit

def view(ref,live):
    # Compare within pairs using dot products with the difference of centroids.
    # Use float64 here; audit33 does an independent exact integer calculation.
    x=ref.astype(np.float64).mean(1)
    mid=(x+x[np.arange(10)^1])*.5
    gap=x-x[np.arange(10)^1]
    margins=np.einsum('bqd,bd->bq',live,gap)-(mid*gap).sum(-1)[:,None]
    each=np.where(np.abs(margins)<1e-10,.5,margins>0)
    return float(each.mean())


def centered(maps):
    x=maps.astype(np.float64)
    x-=x.mean(-1,keepdims=True)
    return x/np.maximum(np.sqrt((x*x).sum(-1,keepdims=True)),1e-12)


def baseline(x):
    # Each view is an independent draw. Within a pair, match symbol frequencies
    # pooled over the two training histories' observed responses. No person ID.
    rng=np.random.default_rng(33015)
    u=rng.random(x.shape,dtype=np.float32)
    for j in range(0,10,2):
        p=x[j:j+2]
        z=u[j:j+2]
        u[j:j+2]=(z>=(p<0).mean()).astype(np.int8)-(z<(p<=0).mean()).astype(np.int8)
    assert set(np.unique(u)).issubset({-1.,0.,1.})
    return u.astype(np.int8)


def fixed_width(ref,live,n):
    # Use common readout matrices, sampled independently of the input adapter.
    # No fitting, labels, pooling across individuals or tuning. Same random
    # directions for every subject. A 9x9 input also passes through this map.
    scores=[]
    r,q=[t.nn.functional.normalize(t.from_numpy(x).float(),dim=-1) for x in (ref,live)]
    gen=t.Generator().manual_seed(33181)
    for i in range(12):
        w=t.randn(4096,81,generator=gen)[:n*n]
        scores.append(view(tri(r@w).numpy(),tri(q@w).numpy()))
    return dict(mean=float(np.mean(scores)),repeats=scores)


def subset(ref,live,k):
    rng=np.random.default_rng(33444+k)
    subs=[]
    for i in range(32):
        idx=rng.choice(ref.shape[-1],size=k,replace=False)
        subs.append(view(ref[...,idx],live[...,idx]))
    return dict(mean=float(np.mean(subs)),repeats=subs)


def details(maps):
    # Compare identical questions with XY vs YX history, or identical history
    # with two questions, or switch to another topic at fixed order/query type.
    z=maps.reshape(10,2,32,2,-1)
    changed=z[:,0]!=z[:,1]
    # Per cell and for each order/question, exact average across 32*31 topic pairs.
    eq=0
    for sign in (-1,0,1):
        count=(z==sign).sum(2)
        eq+=int((count*(count-1)).sum())
    return dict(order=float(changed.mean()),order_any=float(changed.any(-1).mean()),
                query=float((z[:,:,:,0]!=z[:,:,:,1]).mean()),topic=1-eq/(10*2*2*32*31*z.shape[-1]),
                peers=float((maps[0::2]!=maps[1::2]).mean()),active=float((maps!=0).mean()))


def main(out=OUT):
    assert lock()==json.loads((out/'inputs.json').read_text())
    report={}
    for n in SIZES:
        path=out/f'n{n}.npz'
        row=audit(path)
        with np.load(path) as z:
            ref,q=z['train_ref'],z['train_live']
            noise=baseline(np.concatenate([ref,q],axis=1))
            assert view(ref,q)==row['train']['identity']
            assert view(z['frozen_ref'],z['frozen_live'])==row['frozen']['identity']
            row['noise']=view(noise[:,:128],noise[:,128:])
            row['centered']=view(centered(ref),centered(q))
            row['reset_fixed_ref']=view(ref,z['zero_live'])
            row['projection81']=fixed_width(ref,q,n)
            row['sample4']=subset(ref,q,4)
            if n>=9:
                row['sample81']=subset(ref,q,81)
            row['sensitivity']={name:details(x) for name,x in (
               ('live',q),('lag8',z['train_lag8']),('frozen',z['frozen_live']),
               ('zero',z['zero_live']),('noise',noise[:,128:]))}
            row['input_distinct']=float(np.mean([len({p.tobytes() for p in x.reshape(128,-1)}) for x in z['projected']]))
            row['input_choices_collide']=float((z['projected'][:,:,0]==z['projected'][:,:,1]).all(-1).mean())
            row['trace_hash']=digest(path)
        report[str(n)]=row
        keys=['train','frozen','zero','train_lag8']
        print(n,*[round(row[k]['identity']*100,2) for k in keys],
            *[round(x*100,2) for x in [row['centered'],row['noise'],row['projection81']['mean'],row.get('sample81',{'mean':0})['mean'],row['sample4']['mean']]],
            'order/topic/lag8',*[round(x*100,2) for x in [row['sensitivity']['live']['order'],row['sensitivity']['live']['topic'],row['sensitivity']['lag8']['order']]],
            'maps',row['train']['distinct_mean'],'input',row['input_distinct'])
    path=out/'measurements.json'
    if path.exists():
        assert json.loads(path.read_text())==report
    else:
        write(path,report)
    return report

if __name__=='__main__':
    main()
