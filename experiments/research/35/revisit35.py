"""A second encounter with the old cue distinguishes two possible histories.

The generator and the evaluator see the counterfactual. The learned maps see
only observed trits. No candidate lists, item numbers or change flags enter
the fitter. The optional readout has no effect on the actual state transition.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
from corpus35 import OUT, ROOT, SEEDS, TARGET, Bank, digest, t, np, save
from confidence35 import Fresh, Novel, SPLITS
from individual35 import Individual
from network35 import normalize
from temporal35 import ContextShift
from overlap35 import DEFAULT_RIDGE
from mixed35 import encoded, design, FILL_Q, FILL_A, OPEN, cues, save_ev

FOLDER=OUT/'revisit'
METHODS=('plain','shift','latest','directional','confirmed','lookup')
CASES=('direct','casual_question','casual_cue','two_interruptions')
STEPS=('prefix','revisit')


def stories(seed,partition,world):
    """Each adjacent pair guarantees identical word counts in the two lives."""
    _,conditional,truth,perm = design(seed)
    switches=conditional[partition].repeat(2)
    assert switches.shape==(40,) and switches.sum()==20
    rng=np.random.default_rng(359901+seed+partition*1000)
    first=rng.permutation(np.arange(20)%2).repeat(2)
    keep=np.zeros(20,dtype=bool)
    slots=np.flatnonzero(switches[::2])
    keep[rng.permutation(slots)[:5]]=True
    keep=keep.repeat(2)
    order=[rng.permutation(40) for _ in range(4)]
    data=truth[partition,world]
    later=data[1-first,np.arange(40)]
    histories,targets=[],[]
    for stay in (keep,switches&~keep):
        current=np.where(stay[None,:],data,later[None,:])
        visits=[]
        for n,idx in enumerate(order):
            direction=first[idx]^(n%2)
            answer=(data if n<2 else current)[direction,idx]
            visits.append(np.stack((TARGET[idx],direction,answer),1))
        histories.append(np.concatenate(visits))
        targets.append(current)
    left,right=histories
    # Before seeing any model outputs, enforce all matched-pair constraints.
    assert np.array_equal(left[:80],right[:80])
    assert np.array_equal(left[:,:2],right[:,:2])
    assert np.array_equal(left[120:],right[120:])
    assert np.array_equal(np.sort(left[:,2]),np.sort(right[:,2]))
    assert np.array_equal(left[:,2]!=right[:,2],
                          np.r_[np.zeros(80,bool),switches[order[2]],np.zeros(40,bool)])
    assert np.array_equal((targets[0]!=targets[1]).sum(0),switches.astype(int))
    for s,goal in zip(histories,targets):
        last=s[120:][s[120:,0].argsort()]
        assert np.array_equal(last[:,2],later)
        assert np.array_equal(np.sort(s[:,2]),np.repeat(TARGET,4))
        assert np.array_equal(goal[1-first,np.arange(40)],later)
    return np.stack(histories),np.stack(targets),switches,perm


@dataclass
class TwoDirections:
    # Columns 0:256 and 256:512 forecast the two conditional observations.
    # Column 512 is the support sign. This object also keeps two controls
    # used only for measurement. The directional regressor does not use them.
    matrix: t.Tensor
    latest: t.Tensor
    rows: t.Tensor
    paired: t.Tensor

    @classmethod
    def fit(cls,x,y,axis):
        grouped={}
        for row,key in enumerate(x.to(t.int8).numpy()):
            grouped.setdefault(key.tobytes(),[]).append(row)
        xs=[]; pairs=[]; support=[]; last=[]
        for ids in grouped.values():
            xs.append(x[ids[-1]])
            last.append(y[ids[-1]])
            # Direction is estimated from what the individual observed before
            # this particular question. A missing cue supplies no target.
            buckets={-1:[],1:[]}
            for i in ids:
                s=axis.cue(y[max(0,i-2):i])
                if s: buckets[s].append(i)
            pairs.append(t.stack([y[v[-1]] if v else t.zeros_like(y[0])
                                  for v in buckets.values()]))
            enough=all(len(v)>=2 for v in buckets.values())
            stable=all(t.equal(y[j],y[ids[0]]) for j in ids)
            support.append(1. if stable or enough else -1.)
        rows=normalize(t.stack(xs))
        pair=t.stack(pairs)
        transform=rows.T@t.linalg.solve(rows@rows.T+DEFAULT_RIDGE*t.eye(len(rows)),
                                        t.eye(len(rows)))
        targets=t.cat((pair.flatten(1),t.tensor(support)[:,None]),1)
        return cls(transform@targets,transform@t.stack(last),rows,pair)

    def read(self,questions,axis,recent,quant):
        x=normalize(questions)
        direction=axis.cue(recent)
        response=x@self.matrix
        last=quant(x@self.latest)
        if not direction:
            none=t.zeros_like(last)
            return last,none,none,none
        j=int(direction>0)
        guess=quant(response[:,j*256:(j+1)*256])
        guarded=guess.masked_fill(response[:,512:]<=0.,0.)
        # Lookup has the same training examples and cue. It can store them.
        strength,index=(x@self.rows.T).topk(2,dim=1)
        closest=self.paired[index[:,0],j]
        closest=closest.masked_fill((strength[:,:1]-strength[:,1:])<=1e-6,0.)
        return last,guess,guarded,closest


def observations(z,story):
    events=[]
    for q,context,reply in story:
        events.extend([(OPEN,int(cues(0,0)[context])),(int(q),220+int(reply))])
    return z[np.asarray(events).T].unbind(0)


def ask(p,z,x,y,axis,perm):
    net=p.net
    c=net.c
    actual=p.reply_codes(y)
    fitted=TwoDirections.fit(x,actual,axis)
    update=ContextShift.fit(x,actual)
    catalog=p.reply_codes(z[220+perm])
    saved=net.m
    all_picks=[]; all_pass=[]; signs=[]
    for trial in CASES:
        for label in (0,1):
            net.m=saved
            recent=list(actual[-2:])
            def preview(q,r):
                # Test worlds branch at one point and never change a weight.
                extra=p.reply_codes(z[r])
                before=net.predict(z[q][None,None])
                net.m=before.offset+c.gain*c.expand(extra[None])
                recent.append(extra[0])
            preview(OPEN,int(cues(0,2 if trial=='casual_cue' else 0)[label]))
            if trial=='two_interruptions':
                for _ in range(2):
                    preview(FILL_Q,FILL_A)
            query=z[TARGET+(120 if trial=='casual_question' else 0)]
            pred=net.predict(query[None])
            b=c.code(pred.drive[0])
            old=update.contribution(p,pred,query,recent[-2:]) if update else b
            output=t.cat((b,old,*fitted.read(query,axis,recent[-2:],c.code)))
            decision=p.match(output,catalog)
            winner=perm[decision.scores.argmax(-1).numpy()]
            picks=np.where(decision.margin.numpy()>1e-6,winner,-1)
            all_picks.append(picks.reshape(len(METHODS),40))
            all_pass.append((decision.choice.numpy()>=0).reshape(len(METHODS),40))
            signs.append(axis.cue(recent[-2:]))
    net.m=saved
    assert p.turn==len(x)
    shape=(len(CASES),2,len(METHODS),40)
    return (np.stack(all_picks).reshape(shape).astype('i2'),
            np.stack(all_pass).reshape(shape),
            np.array(signs,'i1').reshape(len(CASES),2))


@t.no_grad()
def run(z,seed,part,world):
    stories2,truth,differ,perm=stories(seed,part,world)
    common=Individual(seed)
    q,y=observations(z,stories2[0,:80])
    for x,r in zip(q,y): common.commit(x,r)
    axis=ContextShift.fit(q,common.reply_codes(y))
    if axis is None: raise AssertionError('No two-way cue fit in the prefix')
    prefix=ask(common,z,q,y,axis,perm)
    final=[]
    for log in stories2:
        p=common.clone()
        x,r=observations(z,log)
        assert t.equal(q,x[:160]) and t.equal(y,r[:160])
        for a,b in zip(x[160:],r[160:]): p.commit(a,b)
        final.append(ask(p,z,x,r,axis,perm))
    assert common.turn==160
    # step, twin, trial, cue, method, question. The prefix needs one evaluation.
    return {name:np.stack([np.stack([prefix[k],prefix[k]]),
                           np.stack([f[k] for f in final])])
            for k,name in enumerate(('picks','gate','signs'))}


def generate():
    records=[]
    for cls in (Bank,Fresh,Novel):
        for seed,z in encoded(cls()).items():
            for part,world in np.ndindex(2,2):
                records.append(run(z,seed,part,world))
        print('Replayed',cls.__name__,flush=True)
    return {k:np.stack([a[k] for a in records]).reshape(3,20,*a0.shape)
            for k,a0 in records[0].items()}


def summarize(ev):
    for line in (ROOT/'revisit-plan.sha256').read_text().splitlines():
        expected,path=line.split('  ',1)
        assert digest(ROOT/path)==expected
    a,gate,signs=(ev[n] for n in ('picks','gate','signs'))
    assert a.shape==gate.shape==(3,20,2,2,4,2,6,40)
    assert np.all(~gate|(a>=0)) and np.all((a>=-1)&(a<60))
    assert np.array_equal(a[:,:,0,0],a[:,:,0,1])
    assert np.array_equal(gate[:,:,0,0],gate[:,:,0,1])
    assert not signs[:,:,:,:,-1].any()
    assert np.all(a[:,:,:,:,-1,:,3:]==-1)
    assert np.all((signs[:,:,:,:,0,0]*signs[:,:,:,:,0,1])==-1)
    meta=[stories(s,p,w) for s in SEEDS for p,w in np.ndindex(2,2)]
    goal=np.stack([v[1] for v in meta])
    mask=np.stack([v[2] for v in meta])
    assert mask.sum()==400 and (~mask).sum()==400
    out={}
    for bank,step,trial in np.ndindex(3,2,4):
        root=out.setdefault(SPLITS[bank],{}).setdefault(STEPS[step],{})
        item=root[CASES[trial]]={}
        for i,name in enumerate(METHODS):
            y=a[bank,:,step,:,trial,:,i,:]
            yes=gate[bank,:,step,:,trial,:,i,:]
            good=(y==goal)
            four=good.all((1,2))
            if not step or name=='latest':
                assert not four[mask].any()
            d=item[name]={}
            for kind,sub in [('stable',~mask),('changed',mask)]:
                take=np.broadcast_to(sub[:,None,None],good.shape)
                correct=int(good[take].sum())
                none=int((y[take]<0).sum())
                assert int(take.sum())==1600 and correct+none<=1600
                d[kind]=dict(four=int(four[sub].sum()),
                    four_after_gate=int((good&yes).all((1,2))[sub].sum()),
                    by_seed=four[sub].reshape(5,-1).sum(1).tolist(),
                    correct=correct,skip=none,wrong=1600-correct-none)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=FOLDER)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if not args.verify: save_ev(args.out,'evidence',generate())
    with np.load(args.out/'evidence.npz',allow_pickle=False) as z:
        d=summarize(dict(z))
    save(args.out/'scores.json',d)
    print('Order',METHODS)
    for k,v in d.items():
        for case,row in v['revisit'].items():
            print(k,case,*[(m['changed']['four'],m['stable']['four']) for m in row.values()])
