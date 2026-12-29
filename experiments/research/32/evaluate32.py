"""Only evaluate after the frozen snapshots, plans and code are sealed."""
from fit32 import manifest
from relay32 import Head, MODES, ROOT, t
from samples32 import (OUT,R,STARTS,P,Data,backbone,blind,ordered,test_start,
                       save,avg,LAGS,unit,json,np,digest)

N=32
ALL=('legacy',*MODES,'feedback')


def read_head(base,mode,out=OUT):
    head=Head(mode)
    head.load_state_dict(t.load(out/f'{base}_{mode}.pt',map_location='cpu',weights_only=True))
    return head.eval().requires_grad_(False)


def forward(core,heads,mode,a,k):
    if mode=='legacy':
        q=core.memory(a)
        return dict(b=a,q=q,scores=(unit(q).unsqueeze(-2)*unit(k)).sum(-1))
    if mode=='feedback':
        return heads['ternary'](a,k,feedback=True)
    return heads[mode](a,k)


def arrange(x):
    return x.reshape(P,2,N,2,-1)


def separable(x):
    # If either type of question sees the same vector after reversing history,
    # or both questions have identical inputs in one history, all4 is impossible.
    v=arrange(x)
    order=(v[:,0]!=v[:,1]).any(-1).all(-1)
    query=(v[:,:,:,0]!=v[:,:,:,1]).any(-1).all(1)
    return order & query


def summary(scores):
    s=arrange(scores)
    delta=s[...,1]-s[...,0]
    pred=(delta>1e-6).long()-(delta< -1e-6).long()
    target=t.tensor([[1,-1],[-1,1]])[None,:,None,:]
    hits=pred==target
    ok=hits.all(1).all(-1)
    both_switched=(pred[:,0]*pred[:,1]<0).all(-1)
    assert not (ok & ~both_switched).any()
    return (dict(one=avg(hits),all4=int(ok.sum()),both_now=int(hits[...,0].all(1).sum()),
                 both_first=int(hits[...,1].all(1).sum()),flips=int(both_switched.sum()),
                 ties=int((pred==0).sum()),topics=ok.sum(0).tolist(),
                 seeds=ok.reshape(P//2,-1).sum(-1).tolist()),hits,ok)


def compare(left,right):
    # '+': right improved on left. Count both individual and topic-level changes.
    a,b=left
    c,d=right
    dif=d.sum(0)-b.sum(0)
    return dict(gained=int((~a & c).sum()),lost=int((a & ~c).sum()),
                gained4=int((~b & d).sum()),lost4=int((b & ~d).sum()),
                topic_win_tie_loss=[int(v.sum()) for v in (dif>0,dif==0,dif<0)])


def negative(a):
    a4=arrange(a)
    gen=t.Generator().manual_seed(32222)
    def random_map(n):
        return t.randint(-1,2,(P,n,81),generator=gen).float().expand_as(a)
    return dict(opposite=a4.flip(1).reshape_as(a),zero=t.zeros_like(a),
                other_topic=a4.roll(1,2).reshape_as(a),constant=random_map(1),
                per_question=random_map(a.size(1)))


def old_report(scores,gold):
    assert scores.shape==gold.shape
    pos=gold.any(-1)
    rank=gold.gather(-1,scores.argsort(descending=True,stable=True))[pos].long().argmax(-1)
    return dict(top1=avg(rank==0),top3=avg(rank<3),count=rank.numel(),
                ties=int(((scores==scores.amax(-1,keepdim=True)).sum(-1)[pos]>1).sum()))


def ensure_lock():
    sealed=json.loads((OUT/'lock.json').read_text())
    assert sealed==manifest(), 'Changed model, code or data'
    old=json.loads((R/'31/results/lock.json').read_text())
    for file,check in sealed.items():
        if file in old:
            assert check==old[file],file


@t.no_grad()
def run(out=OUT):
    ensure_lock()
    hold,reference=blind()
    d=Data()
    scores={}
    logs={}
    # Full stage traces retained for the primary no-delay comparison.
    trace={}
    for base in STARTS:
        core,h=backbone(base)
        h,a_old,k_old,gold=test_start(core,h,d)
        heads={m:read_head(base,m) for m in MODES}
        group=logs[base]=dict(old={},hold={},reference={},controls={})
        for m in ALL:
            score=forward(core,heads,m,a_old,k_old)['scores']
            scores[f'{base}_old_{m}']=score.numpy()
            group['old'][m]=old_report(score,gold)
        for title,items in [('hold',hold),('reference',reference)]:
            for lag,a,k,y in ordered(core,h,items,LAGS):
                # Candidate lists are identical across order and question type.
                banks=k.reshape(P,2,N,2,2,225)
                assert t.equal(banks,banks[:,:1,:,:1].expand_as(banks))
                ab=separable(a)
                log=group[title][str(lag)]=dict(a_possible=int(ab.sum()))
                rows={}
                keep=base=='birth' and title=='hold' and lag==0
                if keep:
                    trace.update(a=a.to(t.int8).numpy(),keys=k.to(t.int8).numpy())
                for m in ALL:
                    r=forward(core,heads,m,a,k)
                    s=r['scores']
                    stat,hits,ok=summary(s)
                    # Cross-check the order convention against separately generated labels.
                    assert t.equal(arrange(s).argmax(-1)[hits],y.reshape_as(hits)[hits])
                    if m!='feedback':
                        assert not (ok & ~separable(r['b'])).any()
                    assert not (ok & (~ab | ~separable(r['q']))).any()
                    stat.update(b_possible=int(separable(r['b']).sum()),
                                q_possible=int(separable(r['q']).sum()))
                    if m=='feedback':
                        assert t.equal(r['scores0'],plain)
                        stat['b_changed']=int((r['b0']!=r['b']).any(-1).sum())
                        stat['q_changed']=int((r['q0']!=r['q']).any(-1).sum())
                    if m=='ternary':
                        plain=s
                    if keep:
                        for name in ('b','q','f'):
                            if name in r:
                                val=r[name]
                                trace[m+'_'+name]=(val if m=='continuous' and name=='b' else val.to(t.int8)).numpy()
                    scores[f'{base}_{title}_{lag}_{m}']=arrange(s).numpy()
                    rows[m]=(hits,ok)
                    log[m]=stat
                    if title=='reference' and m=='legacy':
                        with np.load(R/'31/results/new_scores.npz') as f:
                            assert np.array_equal(f[f'{base}_decoder_{lag}'],arrange(s).numpy())
                    if title=='hold' and lag==0:
                        # Permuting candidate order must permute scores, never the chosen content.
                        swapped=forward(core,heads,m,a,k.flip(-2))['scores'].flip(-1)
                        assert t.allclose(s,swapped,atol=1e-6,rtol=0)
                        controls=group['controls'][m]={}
                        for kind,bad in negative(a).items():
                            neg=forward(core,heads,m,bad,k)
                            report,_,_=summary(neg['scores'])
                            if kind in ('zero','constant'):
                                assert report['all4']==0
                            if kind=='opposite':
                                assert t.equal(arrange(neg['scores']),arrange(s).flip(1))
                            controls[kind]=report
                            scores[f'{base}_controls_{kind}_{m}']=arrange(neg['scores']).numpy()
                for left,right in [('direct','ternary'),('continuous','ternary'),
                                   ('random','ternary'),('ternary','feedback')]:
                    log[f'{left}_to_{right}']=compare(rows[left],rows[right])
                if title=='hold':
                    print(base,lag,log['a_possible'],[(m,log[m]['all4'],round(log[m]['one'],3)) for m in ALL])
    save(out/'report.json',logs)
    np.savez_compressed(out/'scores.npz',**scores)
    np.savez_compressed(out/'trace.npz',**trace)


if __name__=='__main__':
    run()
