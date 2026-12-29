"""Small archival cross-check through NumPy matrix operations, no online updates."""
from archive import DATA,CASES,MODES,Q,SEEDS,design,np,json
from boundary import make,inputs,unit,batch,t


def tri(x,t=.42):
    return (x>t).astype(float)-(x < -t).astype(float)


def rounding(K,R,ridge,queries):
    # Replay only the offending stream's precomputed matrices at float32.
    # Use no transition model, decoder update or candidate lookup.
    as_keys=lambda x:t.nn.functional.normalize(t.tensor(np.sign(x),dtype=t.float32),dim=-1)
    W=t.zeros(1,1024,256)
    P=t.eye(1024)[None]
    for k,r in zip(as_keys(np.stack(K)[:,None,None]),t.tensor(np.stack(R)[:,None,None],dtype=t.float32)):
        err=r-k@W
        h=k@P
        gain=h/(ridge+(h*k).sum(-1,keepdim=True))
        W.addcmul_(gain.mT,err)
        P.addcmul_(gain.mT,h,value=-1.)
    return [(16*t.nn.functional.normalize(as_keys(k[None])@W,dim=-1))[0].numpy()
            for _,k,_ in queries]


def inspect(tag,seed,p,w,mode,bank):
    rows,_,_,_=design(seed)
    fixed=make(tag,seed)
    c=fixed.c
    code=bank.project(seed,1024,True)
    z=code.numpy().astype(float)
    theta,gain,decay,bias,basis,source,sign,mate,ctx=(
        getattr(c,k).numpy() for k in ('theta','gain','decay','bias','map','source','sign','mate','context_source'))
    answer=tri(unit(tri(z*gain,theta))@basis)
    assert np.array_equal(answer,c.content(code).numpy())
    expand=tri(unit(answer)@basis.T,theta)

    def compute(state,x):
        prev=tri(state,theta)
        h=(prev[source]*sign).sum(-1)/np.sqrt(source.shape[1])
        split=1024-c.spec.context
        parts=[x[...,:split]*x[...,mate[:split]],x[...,split:]*prev[ctx[split:]]]
        key=unit(np.concatenate(parts,axis=-1))
        off=decay*state+gain*(.32*x+.14*h+bias)
        return key,off

    def push(state,q,r):
        key,off=compute(state,z[q])
        return key,off+gain*expand[r]
    K,R=[],[]
    state=np.zeros(1024)
    for q,color,answer_id in rows[2*p+w]:
        if mode!='continuous': state=np.zeros(1024)
        seq=[(280,281+color)]
        if mode=='interrupted':seq.append((290,291))
        seq.append((q,220+answer_id))
        for x,r in seq:
            k,state=push(state,x,r)
            K.append(k)
            R.append(answer[r])
    W,_,D=batch(np.stack(K),np.stack(R),fixed.ridge,.70)
    y=answer[220:280]
    end=state
    with np.load(DATA/(tag+'.npz')) as f:
        pick=(MODES.index(mode),SEEDS.index(seed),slice(None),p,w)
        ix,passed,top,flips=[f[k][pick] for k in ('ix','accept','top','change')]
    result=dict(tag=tag,seed=seed,partition=p,world=w,mode=mode,decisions=0,
                wrong_winner=0,wrong_gate=0,different_a_count=0,different_b_count=0,max_top_error=0.)
    for j,case in enumerate(CASES):
        ab=[]
        inspect_b=[]
        for color in (0,1):
            state=end if case=='end' else np.zeros(1024)
            _,state=push(state,280,281+color+{'cue_near':3,'cue_casual':6}.get(case,0))
            if case=='after': _,state=push(state,290,291)
            if case=='cold': state=np.zeros(1024)
            key,off=compute(state,z[Q+{'q_near':60,'q_casual':120}.get(case,0)])
            latent=16*unit(key@W)
            b=tri(latent)
            inspect_b.append((latent,key,off))
            a=tri(off+gain*tri(unit(b)@basis.T,theta),theta)
            ab.append((a,b))
            dot=lambda v:np.sqrt(np.maximum(((v@D)*v).sum(-1),1.e-12))
            scores=b@D@y.T/(dot(b)[:,None]*dot(y))
            largest=np.sort(scores,axis=-1)[:,-2:]
            best,gap=largest[:,1],largest[:,1]-largest[:,0]
            winner=np.where(gap>1.e-6,scores.argmax(-1),-1)
            result['decisions']+=len(winner)
            result['wrong_winner']+=int((ix[j,color]!=winner).sum())
            result['wrong_gate']+=int((passed[j,color]!=((best>=.32)&(gap>=.08))).sum())
            result['max_top_error']=max(result['max_top_error'],float(abs(best-top[j,color]).max()))
        for i,name in enumerate(('a','b')):
            diff=(ab[0][i]!=ab[1][i]).sum(-1)
            result['different_'+name+'_count']+=int((flips[j,:,i]!=diff).sum())
            for n in np.flatnonzero(flips[j,:,i]!=diff):
                detail=dict(case=case,question=int(Q[n]),port=name,
                            archived=int(flips[j,n,i]),closed=int(diff[n]))
                if i:
                    values=np.stack([y[0][n] for y in inspect_b])
                    col,bit=np.unravel_index(np.abs(np.abs(values)-.42).argmin(),values.shape)
                    detail.update(nearest_color=int(col),coordinate=int(bit),raw_values=values[:,bit].tolist())
                    replay=rounding(K,R,fixed.ridge,inspect_b)
                    new_b=np.stack([tri(v[n]) for v in replay])
                    new_a=np.stack([tri(o[n]+gain*tri(unit(bv)@basis.T,theta),theta)
                                    for (_,_,o),bv in zip(inspect_b,new_b)])
                    redo=[int((v[0]!=v[1]).sum()) for v in (new_a,new_b)]
                    assert np.array_equal(redo,flips[j,n])
                    rescored=new_b@D@y.T/(dot(new_b)[:,None]*dot(y))
                    assert np.allclose(rescored.max(1),top[j,:,n],rtol=0,atol=1.0e-6)
                    detail.update(float32_values=[float(v[n,bit]) for v in replay],float32_changes=redo,
                                  float32_top_error=float(abs(rescored.max(1)-top[j,:,n]).max()))
                result.setdefault('exceptions',[]).append(detail)
    return result


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    bank=inputs()
    selected=[('rls_half',19,0,0),('rls_all',71,0,1),('fine_half',997,1,1)]
    report=[inspect(*row,mode,bank) for row in selected for mode in MODES]
    assert all(not x['wrong_winner'] and not x['wrong_gate'] for x in report)
    for row in report:
        cases=row.get('exceptions',[])
        assert not cases or any('float32_changes' in c for c in cases)
        assert row['max_top_error']<(1.e-3 if cases else 2.e-6)
    print(json.dumps(report,indent=2))
