"""Does a predicted snapshot help beyond the known past and current question?"""
import argparse
from pathlib import Path
from joint35 import material, Individual, SEEDS, TARGET, OUT, save_ev, save, np, t
from corpus35 import ROOT, digest, pack, unpack
from network35 import tri

FOLDER=OUT/'forecast'
METHODS=('known','last','mean','predict')
PHASES=('incoming_fact','incoming_habit','exact','near','casual','near_unknown','far_unknown')


def forecast(person, x, last):
    """This function cannot see the realized answer or the task type."""
    net=person.net
    c=net.c
    p=net.predict(x[None])
    b=c.code(p.drive[0])
    last=last.expand_as(b)
    typical=c.code(person.relative.center[0]).expand_as(b)
    contents=t.stack([t.zeros_like(b), last, typical, b])
    # Preserve the shape of the original predictor at each matrix multiply.
    states=t.stack([tri(p.offset[0]+c.gain*c.expand(z),c.theta) for z in contents])
    assert t.equal(states[3],p.A[0]) and t.equal(states[0],tri(p.offset[0],c.theta))
    return p.offset[0],states,contents


def assess(person, offset, y):
    c=person.net.c
    actual=person.reply_codes(y)
    return tri(offset+c.gain*c.expand(actual),c.theta),actual


@t.no_grad()
def one(seed, code, story, truth, alternative):
    p=Individual(seed)
    last=t.zeros(1,256)
    state,content,groups=[],[],[]
    for q,r in story:
        x=code[q]
        offset,a,b=forecast(p,x[None],last)
        # Evaluation begins after all four forecasts.
        y=code[r]
        target,last=assess(p,offset,y)
        update=p.commit(x,y)
        assert t.equal(update['actual'][0],target)
        assert t.equal(update['forecast'][0],a[3])
        state.append(t.cat((a,target[None])).transpose(0,1))
        content.append(t.cat((b,last[None])).transpose(0,1))
        groups.append(int(q>=280))
    frozen={k:v.clone() for k,v in p._state().items()}
    alternate=[]
    for i,ids in enumerate((TARGET,TARGET+60,TARGET+120)):
        offset,a,b=forecast(p,code[ids],last)
        target,r=assess(p,offset,code[220+truth[TARGET]])
        swap,_=assess(p,offset,code[220+alternative[TARGET]])
        alternate.append(swap)
        state.append(t.cat((a,target[None])).transpose(0,1))
        content.append(t.cat((b,r[None])).transpose(0,1))
        groups.extend([i+2]*len(ids))
    # No answer is defined for the final 40 probes. Record forecasts only.
    _,unknown,_=forecast(p,code[180:220],last)
    assert p.turn==92 and all(t.equal(v,frozen[k]) for k,v in p._state().items())
    return (t.cat(state).numpy(),t.cat(content).numpy(),np.array(groups,'u1'),
            t.cat(alternate).numpy(),unknown.transpose(0,1).numpy())


def build():
    items=[]
    for seed in SEEDS:
        for fold in range(3):
            code,streams,_,_,_,truth=material(seed,fold)
            for world,story in enumerate(streams['interleaved']):
                items.append(one(seed,code,story,truth[world%2],truth[1-world%2]))
    ev={}
    for name,batch in zip(('state','content','phase','swap','unknown'),zip(*items)):
        cube=np.stack(batch)
        ev[name]=cube if name=='phase' else pack(cube)
    return ev


def summary(x,y,b0):
    # x[...,0:4,:] are forecasts; x[...,4,:] is the future observation.
    pred,true=x[:,:4],x[:,4:]
    at_risk=pred[:,:1]!=true
    failed=pred!=true
    total=true.size
    needed=int(at_risk.sum())
    fixed=(at_risk & ~failed).sum((0,2))
    lost=(~at_risk & failed).sum((0,2))
    assert np.array_equal(needed-fixed+lost,failed.sum((0,2)))
    def units(a): return a/np.maximum(np.linalg.norm(a.astype('f8'),axis=-1,keepdims=True),1.e-12)
    cos=(units(y[:,:4])*units(y[:,4:])).sum(-1).mean(0)
    d=dict(probes=len(x),cells=total,changed_by_answer=needed)
    for j,k in enumerate(METHODS):
        d[k]=dict(errors=int(failed[:,j].sum()),error_rate=float(failed[:,j].mean()),
                  gain=float((fixed[j]-lost[j])/total),recovered=int(fixed[j]),
                  recovery=float(fixed[j]/needed),damaged=int(lost[j]),
                  damage=float(lost[j]/(total-needed)),content_cos=float(cos[j]))
        if b0 is not None:
            other=(pred[:,j]!=b0).mean(-1)
            actual=failed[:,j].mean(-1)
            d[k].update(swap_error=float(other.mean()),closer=int((actual<other).sum()),
                        same_distance=int((actual==other).sum()))
    return d


def score(ev):
    for line in (ROOT/'forecast-plan.sha256').read_text().splitlines():
        sha,path=line.split('  ',1)
        assert digest(ROOT/path)==sha
    groups=ev['phase']
    a=unpack(ev['state'],1024)
    b=unpack(ev['content'],256)
    alt=unpack(ev['swap'],1024)
    unknown=unpack(ev['unknown'],1024)
    assert a.shape==(60,212,5,1024) and b.shape==(60,212,5,256)
    assert not b[:,:,0].any()
    assert np.array_equal(b[:,1:92,1],b[:,:91,4])
    assert np.array_equal(b[:,92:,1],np.repeat(b[:,91:92,4],120,axis=1))
    assert alt.shape==(60,120,1024) and unknown.shape==(60,40,4,1024)
    out={}
    for i,condition in enumerate(PHASES[:5]):
        mask=groups==i
        n=(60,32,40,40,40)[i]
        assert np.all(mask.sum(1)==n)
        x,y=a[mask],b[mask]
        swapped=alt[:,(i-2)*40:(i-1)*40].reshape(-1,1024) if i>=2 else None
        row=summary(x,y,swapped)
        row['per_seed_gain']=[summary(x[j:j+12*n],y[j:j+12*n],None)['predict']['gain']
                              for j in range(0,len(x),12*n)]
        out[condition]=row
    for i,condition in enumerate(PHASES[5:]):
        z=unknown[:,i*20:(i+1)*20]
        out[condition]=dict(probes=int(z.shape[0]*z.shape[1]),
                 changed_from_known={k:float((z[:,:,j]!=z[:,:,0]).mean()) for j,k in enumerate(METHODS)})
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=FOLDER)
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.verify: save_ev(args.out,'evidence',build())
    with np.load(args.out/'evidence.npz',allow_pickle=False) as ev:
        result=score(dict(ev))
    save(args.out/'scores.json',result)
    for name,row in result.items():
        if 'predict' in row:
            print(name,*[round(row[m]['error_rate']*100,2) for m in METHODS],
                  'gain',round(row['predict']['gain']*100,2),
                  'new B',round(row['predict']['content_cos'],3))
        else: print(name,row['changed_from_known']['predict'])
