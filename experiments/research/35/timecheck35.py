"""Try to recover the role of a previous observation without role labels."""
import argparse
from mixed35 import (SEEDS, TARGET, OPEN, FILL_Q, FILL_A, cues, encoded, Bank,
                     Fresh, design, save_ev, save, np, t, Path, OUT)
from joint35 import material
from temporal35 import ContextShift
from individual35 import Individual

FOLDER=OUT/'temporal'
NAMES=('direct','interrupt1','interrupt2','casual_cue','casual_question',
       'opposing_then_current','empty_buffer')
READS=('plain','fixed','recent')


@t.no_grad()
def run_one(seed,z,story,perm):
    person=Individual(seed)
    events = []
    for q, cue, r in story:
        events.extend([(OPEN,int(cues(0,0)[cue])),(int(q),220+int(r))])
    q,r = z[np.array(events).T].unbind(0)
    for x,y in zip(q,r): person.commit(x,y)
    codes = person.reply_codes(r)
    route = ContextShift.fit(q,codes)
    assert route is not None
    catalog=person.reply_codes(z[220+perm])
    picks, cues_used = [], []
    base = person.net.m
    c = person.net.c
    for test in NAMES:
        for label in (0,1):
            recent=list(codes[-2:])
            person.net.m=base
            def preview(x,y):
                reply=person.reply_codes(z[y])
                p=person.net.predict(z[x][None,None])
                person.net.m=p.offset+c.gain*c.expand(reply[None])
                recent.append(reply[0])
            if test=='opposing_then_current':
                preview(OPEN,int(cues(0,0)[1-label]))
            preview(OPEN,int(cues(0,2 if test=='casual_cue' else 0)[label]))
            for _ in range({'interrupt1':1,'interrupt2':2}.get(test,0)):
                preview(FILL_Q,FILL_A)
            if test=='empty_buffer': recent=[]
            query=z[TARGET+(120 if test=='casual_question' else 0)]
            prediction=person.net.predict(query[None])
            all_signals=[c.code(prediction.drive[0])]
            used=[]
            for fixed in (True,False):
                all_signals.append(route.contribution(person,prediction,query,recent[-2:],fixed=fixed))
                used.append(route.cue(recent[-2:],fixed=fixed))
            result=person.match(t.cat(all_signals),catalog)
            best=perm[result.scores.argmax(-1).numpy()]
            picks.append(np.where(result.margin.numpy()>1e-6,best,-1).reshape(3,40))
            cues_used.append(used)
    person.net.m=base
    assert person.turn==160
    return (np.stack(picks).reshape(len(NAMES),2,3,40).astype('i2'),
            np.stack(cues_used).reshape(len(NAMES),2,2).astype('i1'),route.lag)


def generate():
    out=[]
    for bank in (Bank(),Fresh()):
        vectors=encoded(bank)
        for seed in SEEDS:
            original,streams,*_=material(seed,0)
            for log in streams['interleaved']:
                q,r=original[log.T].unbind(0)
                assert ContextShift.fit(q, Individual(seed).reply_codes(r)) is None
            rows,_,_,perm=design(seed)
            for story in rows:
                out.append(run_one(seed,vectors[seed],story,perm))
            print(type(bank).__name__,seed,flush=True)
    return {k:np.stack(v).reshape(2,5,2,2,*np.shape(v[0]))
            for k,v in zip(('ix','cue','lag'), zip(*out))}


def report(ev):
    with np.load(OUT/'mixed/rls_linear.npz') as z:
        assert np.array_equal(ev['ix'][0,:,:,:,0,:,0],z['ix'][1,:,7])
    assert np.all(ev['cue'][:,:,:,:,-1]==0)
    assert np.array_equal(ev['ix'][:,:,:,:,-1,:,0],ev['ix'][:,:,:,:,-1,:,2])
    cond=np.stack([design(s)[1] for s in SEEDS]).repeat(2,axis=-1)
    truth=np.stack([design(s)[2] for s in SEEDS])
    latest=[]
    for seed in SEEDS:
        versions=[]
        for story in design(seed)[0]:
            table={q:r for q,c,r in story}
            versions.append([table[q] for q in TARGET])
        latest.append(versions)
    last=np.array(latest).reshape(5,2,2,1,40)
    assert np.all(((truth==last).sum(3)==1)==cond[:,:,None,:])
    data={}
    for b, label in enumerate(('core','transfer')):
        group={'lag':ev['lag'][b].flatten().tolist()}
        for i,test in enumerate(NAMES):
            row={}
            for j,read in enumerate(READS):
                choices=ev['ix'][b,:,:,:,i,:,j]
                passed=(choices==truth).all((2,3))
                changed=(choices==last).all((2,3))
                assert not (passed&changed&cond).any()
                row[read]=dict(stable=int(passed[~cond].sum()),conditional=int(passed[cond].sum()),
                               latest=int(changed[cond].sum()))
            paired=ev['cue'][b,:,:,:,i]
            row['opposite_cue_pairs']=((paired[...,0,:]*paired[...,1,:])<0).sum((0,1,2)).tolist()
            group[test]=row
            print(label,test,*(list(row[k].values()) for k in READS))
        data[label]=group
    return data


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=FOLDER)
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if not a.verify: save_ev(a.out,'evidence',generate())
    with np.load(a.out/'evidence.npz') as f:
        save(a.out/'scores.json',report(dict(f)))
