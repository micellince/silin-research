from network import *
def lookup(q,k,metric='cos'):
    if metric=='cos':return unit(q)@unit(k).T
    if metric=='ham':return (q.unsqueeze(-2)==k).float().mean(-1)
    if metric=='jac':
        # Each sign is a separate member of the set. Silence is not evidence.
        intersect=((q.unsqueeze(-2)*k)>0).sum(-1)
        return intersect/(q.abs().sum(-1,keepdim=True)+k.abs().sum(-1)-intersect).clamp_min(1)
    raise ValueError(metric)

def baselines(d,ix):
    raw=d.raw[:,ix,0]; z=d.z[:,ix,0]; q=d.code[:,ix,0]
    scores={'A':lookup(raw,d.lookup['raw']),'Acenter':lookup(raw-d.mu,d.lookup['raw']-d.mu),
            'Az':lookup(z,d.lookup['z']),'Atri':lookup(q,d.keys),
            'Aham':lookup(q,d.keys,'ham'),'Ajac':lookup(q,d.keys,'jac')}
    own=d.owner.unsqueeze(0)==t.arange(2)[:,None]
    scores['Aown']=scores['A'].masked_fill(~own[:,None,:],-1e4)
    # Decoders use 31 judged pairs. No validation feedback in the fit.
    for key,allx,k in [('B',d.raw-d.mu,d.lookup['raw']-d.mu),('Btri',d.code,d.keys)]:
        xs=unit(allx[:,:,0]); ys=unit(k); ixtr=d.gold[0,:60].any(-1).nonzero().flatten()
        assert d.gold[:,ixtr].sum()==2*len(ixtr)
        X,Y=xs[:,ixtr],ys[d.gold[:,ixtr].float().argmax(-1)]
        correction=t.linalg.solve(X@X.mT+.2*t.eye(len(ixtr)),Y-X)
        scores[key]=lookup(xs[:,ix]+(xs[:,ix]@X.mT)@correction,k)
        if key=='B':
            # Nearest explicitly taught questions per record. Add a tiny deterministic
            # tail for unseen facts (they remain below any taught fact).
            nearest=xs[:,ix]@X.mT
            mat=-3+scores['A']*.1
            masked=nearest.unsqueeze(-1).masked_fill(~d.gold[:,None,ixtr],-1e4)
            scores['Bteach']=t.maximum(mat,masked.amax(2))
    return {n:doubled(s) for n,s in scores.items()}

def maskscores(d,ix,s):
    return s.masked_fill(~d.known[ix],-1e4)
def metrics(d,ix,s,cut=None):
    # Keep all 10 independent rows until after producing paired metrics.
    y=doubled(d.gold[:,ix]); pos=y.any(-1)
    s=maskscores(d,ix,s)
    order=t.argsort(s,dim=-1,descending=True,stable=True)
    ranks=(y.gather(-1,order).float().argmax(-1)+1).masked_fill(~pos,0)
    best=s.max(-1).values
    if cut is None:
        cut=[]
        for i in range(0,B,2):
            p=pos[i:i+2];r=ranks[i:i+2];b=best[i:i+2]
            opts=t.cat([b.flatten().unique(),b.max().view(1)+1e-4]).sort().values
            mask=b[None,:,:]>=opts[:,None,None]
            a=(mask & (r==1)).sum((1,2))
            e=(~mask & ~p).sum((1,2))
            primary=a*(~p).sum()+e*p.sum()
            pick=(primary*1000+a).argmax()
            cut.append(float(opts[pick]))
    reject=best<t.tensor(cut).repeat_interleave(2)[:,None]
    hit=t.where(pos,(ranks==1)&~reject,reject)
    m=[]
    for i in range(0,B,2):
        sl=slice(i,i+2)
        r=ranks[sl]; p=pos[sl]
        rr=r[p]
        top=order[sl,:,0]
        v=reject[sl]
        novel=(y[sl]&(d.date>=60)).any(-1)
        avg=lambda x:float(x.double().mean()) if x.numel() else None
        m.append(dict(r1=avg(rr==1),r3=avg(rr<=3),mrr=avg(1./rr),reject=avg(v[~p]),
             acc=avg(hit[sl]),pair=avg((r[:,p[0]]==1).all(0)),covered=avg(~v[p]),
             answered=avg(hit[sl][~v]),split=avg(top[0,p[0]]!=top[1,p[0]]),
             r1old=avg(r[p&~novel]==1),r1new=avg(r[novel]==1),
             own=avg((d.owner[top]==t.arange(2)[:,None])[p]),tie=avg(((s[sl]==best[sl,:,None]).sum(-1)>1)[p])))
    return cut,m,dict(order=order,ranks=ranks,hit=hit,reject=reject,scores=s)

def mean_rows(rows):
    return {k:float(np.mean([r[k] for r in rows if r[k] is not None]))
            if any(r[k] is not None for r in rows) else None for k in rows[0]}

def swap(net,which):
    import copy
    other=copy.deepcopy(net)
    for k,x in other.named_parameters():
        if k in which:x.data.copy_(x.data[t.arange(B)^1])
    return other

def step(net,h,z):
    hh,f,signal=net.advance(h,z)
    code,pred=net.heads(f[:,None,:])
    return hh,signal,code[:,0],pred[:,0]

@t.no_grad()
def replay(net,d,stop=80):
    seq=doubled(d.code if net.hard else d.z)
    h=t.zeros(B,144)
    traces=[]
    for i in range(stop):
        old=h
        h,a,c,p=step(net,h,seq[:,i,0])
        h,_,_,next_pred=step(net,h,seq[:,i,1])
        traces.append((old,a,c,p,next_pred))
    return h,traces

@t.no_grad()
def branches(net,d,h,ix):
    seq=doubled((d.code if net.hard else d.z)[:,ix,0])
    return [(h,*step(net,h,x)[1:],None) for x in seq.unbind(1)]

def collect(traces):
    return t.stack([r[2] for r in traces],1)
