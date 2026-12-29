"""Can one persistent predictor keep stable and conditional associations?"""
from ports35 import (np,t,SEEDS,IX,ROOT,Path,json,save,save_ev,OUT,digest,
                     TARGET,TRUTH,Fresh,Bank,entrance)
from overlap35 import make,VARIANTS
from context.experiment import OPEN, FILL_Q,FILL_A,cues
import argparse,time
from network35 import normalize

TRAIN=('reset','continuous','interrupted')
CASES=('base','cue_near','cue_casual','q_near','q_casual','after','cold','end')
SHAPES=(2,2) # partition of conditional facts x changed history
FOLDER=OUT/'mixed'
def design(seed):
    rng=np.random.default_rng(35775+seed)
    conditional=np.tile([0,1],10)^rng.integers(0,2,10).repeat(2)
    polarity=rng.permutation(np.arange(20)%2)
    first=rng.permutation(np.arange(40)%2)
    order=np.r_[rng.permutation(40),rng.permutation(40)]
    color=first[order]^(np.arange(80)//40)
    # partition, history, cue, query
    answers=np.empty((2,2,2,40),int)
    cond=np.stack([conditional,1-conditional]).astype(bool)
    for part,world,qcode in np.ndindex(2,2,2):
        toggle=polarity ^ world ^ (cond[part]&bool(qcode))
        answers[part,world,qcode]=np.where(toggle.repeat(2),TARGET[np.arange(40)^1],TARGET)
    rows=np.empty((4,80,3),int)
    for i,v in enumerate(answers.reshape(4,2,40)):
        rows[i]=np.stack((TARGET[order],color,v[color,order]),1)
        assert all(sorted(color[order==q])==[0,1] for q in range(40))
        assert np.array_equal(np.sort(rows[i,:,2]),np.repeat(TARGET,2))
        assert np.array_equal(rows[i,:,:2],rows[0,:,:2])
    assert (answers[:,0]!=answers[:,1]).all()
    for i in (0,1):
        assert np.array_equal(answers[i,0,0]!=answers[i,0,1],cond[i].repeat(2))
    return rows,cond,answers,rng.permutation(60)

def encoded(bank):
    with np.load(ROOT/'context/cues.npz') as z:
        _,extra=entrance(t.from_numpy(z['raw']))
    bank.wide=t.cat((bank.wide,extra))
    return {s:bank.project(s,1024,True) for s in SEEDS}

def train(tag,seed,z,mode):
    rows=design(seed)[0]
    b=len(rows)
    a=make(tag,seed,b)
    def push(x,y):
        a.observe(z[x].expand(b,1,-1),z[y].expand(b,1,-1))
    for q,cue,r in rows.transpose(1,2,0):
        if mode!='continuous': a.m.zero_()
        push(OPEN,cues(0,0)[cue,None])
        if mode=='interrupted': push(FILL_Q,FILL_A)
        push(q[:,None],220+r[:,None])
    return a

@t.no_grad()
def probe(net,z,perm):
    logits=[]
    mask=[]
    flips=[]
    top=[]
    prev=net.m.clone()
    turn=net.turn
    candidates=net.c.content(z[220+perm])
    for case in CASES:
        tests=[]
        for color in (0,1):
            net.m=prev.clone() if case=='end' else t.zeros_like(prev)
            net.turn=turn
            def step(q,y):
                net.observe(z[q].expand(4,1,-1),z[y].expand(4,1,-1),learn=False)
            form={'cue_near':1,'cue_casual':2}.get(case,0)
            step(OPEN,int(cues(0,form)[color]))
            if case=='after': step(FILL_Q,FILL_A)
            shift={'q_near':60,'q_casual':120}.get(case,0)
            query=z[TARGET+shift].expand(4,-1,-1)
            out=net.ask(query,candidates,cold=case=='cold')
            # Candidate columns already shuffled. Undo only for scoring.
            ix=out.scores.argmax(-1)
            tests.append((np.where(out.margin.numpy()>1e-6,perm[ix.numpy()],-1),
                          out.choice.numpy()!=-1,out.A,out.B,out.top.numpy()))
        logits.append(np.stack([x[0] for x in tests],1).reshape(2,2,2,40))
        mask.append(np.stack([x[1] for x in tests],1).reshape(2,2,2,40))
        top.append(np.stack([x[4] for x in tests],1).reshape(2,2,2,40))
        flips.append(np.stack([(tests[0][j]!=tests[1][j]).sum(-1).numpy()
                               for j in (2,3)],-1).reshape(2,2,40,2))
    net.m=prev
    net.turn=turn
    return np.stack(logits).astype('i2'),np.stack(mask),np.stack(flips).astype('u2'),np.stack(top)

def simulate(tag,zbank):
    out=[]
    for mode in TRAIN:
        for s in SEEDS:
            z=zbank[s]
            net=train(tag,s,z,mode)
            out.append(probe(net,z,design(s)[3]))
    return {key:np.stack(seq).reshape(len(TRAIN),5,*seq[0].shape)
            for key,seq in zip(('ix','accept','change','top'),zip(*out))}

def measures(ix,accept,change):
    cond,truth=[np.stack([design(s)[i] for s in SEEDS]) for i in (1,2)]
    ok=ix==truth
    four=ok.all((2,3))
    eight=four.reshape(5,2,20,2).all(-1)
    full=(ok&accept).all((2,3))
    switch=((ix[:,:,:,0]!=ix[:,:,:,1])&(ix[:,:,:,0]>=0)&(ix[:,:,:,1]>=0)).mean(2)
    out={}
    for label,subset in [('stable',~cond),('switch',cond)]:
        m=subset.repeat(2,axis=-1)
        assert m.sum()==200 and subset.sum()==100
        flip=change.mean(2)[m].mean(0)
        out[label]=dict(four=float(four[m].mean()),eight=float(eight[subset].mean()),
                        gated=float(full[m].mean()),flip=float(switch[m].mean()),
                        single=float(ok.mean((2,3))[m].mean()),
                        B=float(flip[1]/256),A=float(flip[0]/1024))
    a,b=[out[k]['four'] for k in ('stable','switch')]
    out['balanced']=.5*(a+b)
    out['floor']=min(a,b)
    # A matched subject must get both stable and conditional questions right
    # within the same topic: 2 questions x 2 pairs x 2 worlds x 2 cues.
    out['both_pairs']=float(eight.reshape(5,2,10,2).all(-1).mean())
    return out

def evaluate(ev):
    report={}
    for i,mode in enumerate(TRAIN):
        for j,name in enumerate(CASES):
            r=measures(*(ev[k][i,:,j] for k in ('ix','accept','change')))
            report[mode+'_'+name]=r
            if name=='cold':
                assert r['switch']['four']==0 and r['switch']['B']==0
    return report

def reference():
    # Episode lookup with a known boundary. Stores observed cue and query
    # vectors, never the scoring label. The last-only alternative omits the cue.
    out={}
    for kind in ('episodic','last'):
        table=[]
        for s,z in encoded(Bank()).items():
            rows,_,_,perm=design(s)
            x=normalize(z[rows[:,:,0]])
            c=normalize(z[cues(0,0)[rows[:,:,1]]])
            ids=[]
            for color in (0,1):
                sim=normalize(z[TARGET])@x.mT
                if kind=='episodic':
                    sim=sim+(normalize(z[cues(0,0)[color]])*c).sum(-1)[:,None,:]
                # Last item wins when an exact repeated question is tied.
                j=79-sim.flip(-1).argmax(-1)
                ids.append(np.take_along_axis(rows[:,:,2],j.numpy(),axis=1))
            table.append(np.stack(ids,1).reshape(2,2,2,40))
        pred=np.stack(table)
        z=measures(pred,pred>=0,np.zeros((5,2,2,40,2)))
        out[kind]={k:z[k]['four'] for k in ('stable','switch')}
    return out

def run(folder,verify=False,tags=None):
    folder.mkdir(exist_ok=True,parents=True)
    with t.no_grad():
        z=encoded(Bank())
        reports={}
        start=time.monotonic()
        for tag in tags or VARIANTS:
            if verify:
                with np.load(folder/(tag+'.npz')) as f: ev=dict(f)
            else:
                ev=simulate(tag,z)
                save_ev(folder,tag,ev)
            reports[tag]=r=evaluate(ev)
            print(tag.ljust(14),*(f'{100*r[k][y]["four"]:5.1f}' for k in
                ('reset_base','continuous_end','reset_cue_casual','reset_q_casual','interrupted_after')
                for y in ('stable','switch')),round(time.monotonic()-start,1),flush=True)
        if not tags:
            save(folder/'measures.json',reports)
            save(folder/'positive.json',reference())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=FOLDER)
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('tags',nargs='*')
    a=ap.parse_args()
    run(a.out,a.verify,a.tags)
