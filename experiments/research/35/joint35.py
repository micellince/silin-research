"""Cross two assigned histories inside one individual; no task flag in the loop."""
import argparse,time,tempfile
from individual35 import Individual
from inclination35 import (np,t,ROOT,SEEDS,Path,json,OUT,save,save_ev,data,contrast,
                            vectors,project,pack,normalize)
from corpus35 import Bank,TARGET,IX,histories
from route35 import Route
from deviation35 import bank as joined,held_inputs
from network35 import tri
FOLDER=OUT/'joint'
MODES=('facts','habit','facts_then_habit','habit_then_facts','interleaved')

def material(seed,fold):
    raw,z=joined()
    sensory=project(t.cat([Bank().wide,z]),Route(),seed)
    q,y,held,readout,_=data(fold,seed)
    # Four histories differ ONLY in the two assignments, never text counts.
    facts=[]
    for reverse in range(2):
        h=histories(seed)[0][0].copy()
        if reverse:
            h[TARGET,1]=h[TARGET.reshape(-1,2)[:,::-1].flatten(),1]
        h[:,1]+=220
        facts.append(h)
    habits=[280+np.stack([q,y[k]],axis=-1) for k in (0,1)]
    for x in (facts,habits):
        assert np.array_equal(x[0][:,0],x[1][:,0])
        assert np.array_equal(np.sort(x[0][:,1]),np.sort(x[1][:,1]))
    inter=np.random.default_rng(352907+seed+fold).permutation([0]*60+[1]*32)
    order=(np.zeros(60,int),np.ones(32,int),np.r_[np.zeros(60,int),np.ones(32,int)],
           np.r_[np.ones(32,int),np.zeros(60,int)],inter)
    def sequence(f,a,o):
        pos=[iter(facts[f]),iter(habits[a])]
        return np.stack([next(pos[i]) for i in o])
    streams={k:np.stack([sequence(f,a,o) for a,f in np.ndindex(2,2)])
             for k,o in zip(MODES,order)}
    truth=np.stack([h[h[:,0].argsort(),1]-220 for h in facts])
    assert np.array_equal(np.flatnonzero(truth[1]!=truth[0]),TARGET)
    questions=280+held_inputs(fold,seed)
    assert np.array_equal(questions[:16],280+held)
    arch=280+np.unique(y)
    assert len(arch)==16 and not set(280+readout)&set(arch)
    return sensory,streams,questions,280+readout,arch,truth

def query(net,code,questions,readout,arch,seed):
    # Compute every signal before the first external memory is constructed.
    allq=np.r_[TARGET+120,questions,180+np.arange(40)]
    sig=net.forecast(code[allq])
    out={}
    candidates=np.arange(220,280)
    for key,cols in [('old',candidates),('plus',np.r_[candidates,arch])]:
        perm=np.random.default_rng(35219+seed).permutation(len(cols))
        content=net.reply_codes(code[cols[perm]])
        decision=net.match(sig.contribution,content)
        j=decision.scores.argmax(-1).numpy()
        chosen=np.where(decision.margin.numpy()>1.e-6,perm[j],-1)
        out[key]=chosen[:40].astype('i2')
        out[key+'_gate']=(decision.choice[:40]>=0).numpy()
        out[key+'_unknown']=(decision.choice[-40:]>=0).numpy()
    test=net.reply_codes(code[readout])
    for name,symbol in [('effect',sig.displacement),('address',sig.contribution)]:
        sim=(normalize(symbol[40:72])@normalize(test).T).reshape(2,8,2,4,2)
        out[name]=(sim[...,0]-sim[...,1]).mean(-1).numpy()
    out['B']=pack(sig.contribution.numpy())
    out['C']=pack(sig.displacement.numpy())
    return out

@t.no_grad()
def simulate(seed,fold):
    code,streams,questions,readout,arch,truth=material(seed,fold)
    out=[]
    for mode in MODES:
        for rows in streams[mode]:
            subject=Individual(seed)
            for x,y in rows:
                subject.commit(code[x],code[y])
            assert subject.turn==len(rows)
            out.append(query(subject,code,questions,readout,arch,seed))
    return {k:np.stack([o[k] for o in out]).reshape(len(MODES),2,2,*out[0][k].shape)
            for k in out[0]},truth

def report(ev):
    # axes seed, fold, order, habit world, fact world, question...
    truth=ev['truth'][:,:,None,:,TARGET]
    r={}
    for i,stage in enumerate(MODES):
        item={}
        if stage!='habit':
            for name in ('old','plus'):
                if stage=='facts' and name=='plus': continue
                choice=ev[name][:,:,i]
                accept=ev[name+'_gate'][:,:,i]
                ok=choice==truth
                paired=ok.all(3)
                both=(ok&accept).all(3)
                silent=ev[name+'_unknown'][:,:,i]
                item[name]=dict(both=float(paired.mean()),
                       both_gated=float(both.mean()),
                       four=float(paired.reshape(5,3,2,20,2).all(-1).mean()),
                       habit_spill=float((choice[:,:,0]!=choice[:,:,1]).mean()),
                       near_unknown=float(silent[...,:20].mean()),
                       far_unknown=float(silent[...,20:].mean()),
                       action_intrusion=float((choice>=60).mean()))
            if stage=='facts':
                assert np.array_equal(ev['old'][:,:,i,0],ev['old'][:,:,i,1])
        if stage!='facts':
            for name in ('effect','address'):
                score=ev[name][:,:,i]
                effect=score*np.array([[1,-1],[-1,1]])[None,None,:,None,None,None,:]
                ok=effect>1.e-6
                joint=ok.all((2,6))
                delta=effect.mean((2,6))
                item[name]={}
                for j,cue in enumerate(('explicit','implicit')):
                    item[name][cue]=dict(four=float(joint[:,:,:,j].mean()),
                        single=float(ok[:,:,:,:,j].mean()),interaction=float((delta[:,:,:,j]>1.e-6).mean()),
                        both_facts=float(joint[:,:,:,j].all(2).mean()),
                        fact_spill=float((np.sign(score[:,:,:,0,j])!=np.sign(score[:,:,:,1,j])).mean()))
            if stage=='habit':
                assert np.array_equal(ev['effect'][:,:,i,:,0],ev['effect'][:,:,i,:,1])
                # A live person, integrated and served one at a time, must
                # reproduce the original laboratory displacement direction.
                with np.load(OUT/'displacement/ctx.npz') as f:
                    z=f['margins'][:,:,0,1,:,:2]
                    d=ev['effect'][:,:,i,:,0].transpose(0,1,3,2,4,5)
                    assert np.allclose(z,d,atol=1.e-6,rtol=0),np.max(abs(z-d))
        r[stage]=item
    return r

def practice(folder,verify=False):
    folder.mkdir(exist_ok=True,parents=True)
    if not verify:
        results=[]
        labels=[]
        start=time.monotonic()
        for seed in SEEDS:
            for fold in range(3):
                row,truth=simulate(seed,fold)
                results.append(row)
                labels.append(truth)
            print('one person at a time',seed,round(time.monotonic()-start,1),'s',flush=True)
        ev={k:np.stack([o[k] for o in results]).reshape(5,3,*results[0][k].shape)
            for k in results[0]}
        ev['truth']=np.stack(labels).reshape(5,3,2,60)
        save_ev(folder,'evidence',ev)
    with np.load(folder/'evidence.npz') as f: ev=dict(f)
    r=report(ev)
    save(folder/'scores.json',r)
    for k,v in r.items():
        z=[v.get('old',{}).get('both'),v.get('plus',{}).get('both')]
        z.extend(v.get('effect',{}).get(c,{}).get('four') for c in ('explicit','implicit'))
        print(k,*['-' if x is None else round(x*100,2) for x in z])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--out',type=Path,default=FOLDER)
    a=ap.parse_args()
    practice(a.out,a.verify)
