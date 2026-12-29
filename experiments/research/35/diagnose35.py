"""Follow-up: use identical fitted weights for multiple pre/post-state readouts.
All candidate comparisons are made downstream; traces of A are measured before.
"""
from run35 import SPECS,train
from corpus35 import (Bank,SEEDS,histories,OUT,IX,TARGET,index_map,tri,save,
                      Path,np,t,json,NAMES,pack)
from network35 import Circuit,project,normalize
from metrics35 import score_choices,decide,distances,compare_change
import argparse


def stats(ix,top,gap,offset):
    r=score_choices(ix,top,gap,offset)
    a=ix[:,0,offset+TARGET]
    edges=index_map()
    ok=(ix[...,offset+TARGET]==np.stack([histories(s)[1] for s in SEEDS])[...,TARGET])
    w=ok.reshape(5,61,20,2).all(-1)
    j=np.arange(20)
    strict=np.logical_and.reduce([w[:,ids,j] for ids in edges.transpose(0,2,1).reshape(4,20)])
    return dict(hit=r['base'],both=r['default']['both'],flipped=r['reverse']['both'],
        four=r['default']['quartet'],eight=float(strict.mean()),accepted=r['accepted'],
        use_correct=r['accepted_correct'],spill=r['default']['spill'],
        last=float((a==59).mean()),last_six=float((a>=54).mean()))


@t.no_grad()
def step(net,x,content,cold):
    s=net.spec
    c=net.c
    p=net.predict(x,cold=cold)
    def rank(q,target):
        return normalize(q)@normalize(target).T
    keys=c.content(content)
    pure=tri(c.gain*content,c.theta)
    raw=dict()
    raw['drive']=rank(p.drive,content)
    variants={'state':p.A,
              'subtract':t.sign(p.A-tri(p.offset,c.theta)),
              'innovation':tri(p.latent-p.offset,c.theta)}
    for name,z in variants.items():
        raw[name]=rank(z,pure)
        y=net.decode(z,keys)
        raw[name+'_mapped']=rank(y.B,keys)
        raw[name+'_decoder']=y.scores
    return raw,variants


def diagnose(tag,output):
    s=SPECS[tag]
    bank=Bank()
    snaps={}
    scores={}
    for seed in SEEDS:
        codes=project(bank.wide if s.wide else bank.narrow,s,seed)
        h=histories(seed)[0]
        c=Circuit(s,seed)
        traces={}
        levels={}
        for j in range(0,len(h),16):
            net,_=train(c,codes,h[j:j+16])
            for condition in ['cold','warm']:
                parts=[step(net,seq[None].expand(net.batch,-1,-1),codes[220:],condition=='cold')
                       for seq in codes[:220].split(32)]
                for key in parts[0][0]:
                    sc=t.cat([part[0][key] for part in parts],1)
                    levels.setdefault(condition+'_'+key,[]).append(sc.numpy())
                for key in parts[0][1]:
                    z=t.cat([part[1][key].to(t.int8) for part in parts],1)
                    traces.setdefault(condition+'_'+key,[]).append(pack(z.numpy()))
        for key,ls in levels.items():
            scores.setdefault(key,[]).append(np.concatenate(ls,0))
        for key,ls in traces.items():
            bits=np.concatenate(ls,axis=1)[:,None]
            # Here we have one seed, so compute the equivalent counts directly.
            from metrics35 import LOOKUP
            both=[]
            for order in index_map():
                x,y=order.T
                neg,pos=bits[:,:,x]^bits[:,:,y]
                both.append(LOOKUP[neg|pos].sum(-1,dtype=np.int32))
            snaps.setdefault(key,[]).append(np.stack(both,axis=1))
        print(tag,seed,flush=True)
    result={'decision':{},'signal':{}}
    artifact={}
    for key,values in scores.items():
        ix,top,gap=decide(np.stack(values))
        artifact[key]=ix
        result['decision'][key]={k:stats(ix,top,gap,60*i) for i,k in enumerate(NAMES)}
    for key,values in snaps.items():
        a=np.concatenate(values)
        result['signal'][key]={k:compare_change(a,s.width,60*i) for i,k in enumerate(NAMES)}
        artifact[key+'_d']=a.astype(np.uint16)
    for key,r in result['decision'].items():
        x=r['casual']
        print(key.ljust(27),*[round(100*x[k],2) for k in ('hit','both','four','eight','last','last_six','spill')])
    for key,r in result['signal'].items():
        print(key,'casual loc',round(100*r['casual']['local'],2))
    save(output/(tag+'_path.json'),result)
    from metrics35 import save_ev
    save_ev(output/'evidence',tag+'_path',artifact)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('tags',nargs='+')
    args=p.parse_args()
    (args.out/'evidence').mkdir(parents=True,exist_ok=True)
    for tag in args.tags: diagnose(tag,args.out)
