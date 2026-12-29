"""Post-lock diagnostics. No trained component is changed."""
from challenge import initial, held_material, extras, OK, FILL, avg, check_lock, Data, save, t, N
from model import OUT, ROOT, load
from material import np, digest


@t.no_grad()
def separate(net,h,items,extra):
    # No new readout. If two branches have identical input to a
    # deterministic decoder, no choice of decoder weights can separate them.
    b,n=len(net.seeds),len(items)
    x=items[:,:2]
    both=t.cat((x,x.flip(1)),0)
    cur=h.expand(b,2*n,N)
    for i in (0,1):
        cur=net.observe(cur,both[:,i].expand_as(cur),extra[OK].expand_as(cur))
    q=items[:,2:].repeat(2,1,1).flatten(0,1).expand(b,-1,-1)
    result={}
    for lag in range(9):
        if lag in (0,1,4,8):
            expanded=cur.repeat_interleave(2,dim=1)
            z,p,c=net.query(expanded,q)
            stats={}
            for k,m in (('after',expanded),('current',z),('predicted',p),('memory',c)):
                a=m.reshape(b,2,n,2,N)
                delta=(a[:,0]!=a[:,1]).sum(-1)
                # Same question, opposing histories; same history, opposing questions.
                stats[k]=dict(changed_cells=avg(delta),indistinguishable=avg(delta==0),
                    distinguish_both_queries=int((delta>0).all(-1).sum()),
                    distinguish_orders_and_queries=int(((delta>0).all(-1)&
                        (a[:,:,:,0]!=a[:,:,:,1]).any(-1).all(1)).sum()))
            result[str(lag)]=stats
        if lag<len(FILL):
            u,v=FILL[lag]
            cur=net.observe(cur,extra[u].expand_as(cur),extra[v].expand_as(cur))
    return result


def sensitivity(a):
    # Scores [persons,order,topic,question,key]. Compute identities directly,
    # independently of the sign convention in challenge.py.
    correct=(a[...,1]-a[...,0])>1e-6
    choose0=(a[...,0]-a[...,1])>1e-6
    first=choose0[:,0,:,1]&correct[:,1,:,1]
    now=correct[:,0,:,0]&choose0[:,1,:,0]
    return dict(all4=int((first&now).sum()),excluding_puzzle=int((first&now)[:,:-1].sum()),
        count_excluding_puzzle=int(first[:,:-1].size),now=int(now.sum()),first=int(first.sum()),
        both_order_inverted=int(((choose0[:,0,:,0]&correct[:,1,:,0])&
                                 (correct[:,0,:,1]&choose0[:,1,:,1])).sum()))


def generate():
    check_lock()
    d=Data()
    items=held_material(d)
    details={}
    data=np.load(OUT/'challenge_scores.npz')
    for m in ('full','mixed','cold','no_jepa','mixed_no_jepa','wrong','mixed_wrong','birth','mixed_birth','online','mixed_online'):
        counts=sensitivity(data[m+'_0'])
        if not m.endswith('online'):
            net,h,_=initial(d,m)
            counts.update(maps=separate(net,h,items,extras(d)))
        details[m]=counts
    return details


if __name__=='__main__':
    details=generate()
    save('diagnostics.json',details)
    for mode in ('full','mixed','cold'):
        r=details[mode]
        print(mode,r['all4'],r['excluding_puzzle'],r['both_order_inverted'])
        for lag,maps in r['maps'].items():
            print(lag,[round(m['changed_cells'],2) for m in maps.values()],maps['predicted']['distinguish_orders_and_queries'])
