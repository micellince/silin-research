"""Choose thresholds on the old material, then evaluate a locked study once."""
from ports35 import (HOLD,CACHE,CONFIG,encode,Fresh,ALL,suite,read_ev,FILES,
                     np,ROOT,R,OUT,Path,TARGET,TRUTH,IX,SEEDS,digest,json,
                     save,asdict,summary)
import argparse

def select_data(ev):
    # Base plus the corresponding single intervention for each target.
    w=np.stack([np.zeros(40,int),np.arange(1,21).repeat(2)])
    y=TRUTH[:,w,TARGET]
    def keep(k):
        x=ev[k]
        return np.concatenate((x[:,w,TARGET+120].reshape(5,80),x[:,0,180:220]),1)
    return {k:keep(k) for k in ('ix','top','gap','strength')},y

def score(data,rule):
    d,y=data
    passed=((d['ix']>=0)&(d['top']>=rule[0])&(d['gap']>=rule[1])&(d['strength']>=rule[2]))
    ok=(d['ix'][:,:80].reshape(5,2,40)==y)
    kept=passed[:,:80].reshape(5,2,40)
    yes=kept&ok
    return dict(known=int(kept[:,0].sum()),right=int(yes[:,0].sum()),
                wrong=int((kept[:,0]&~ok[:,0]).sum()),
                both=int(yes.all(1).sum()),near=int(passed[:,80:100].sum()),
                far=int(passed[:,100:].sum()))

def tune(ev):
    data=select_data(ev)
    choices=[]
    for floor in range(32,93,4):
        for gap in range(8,49,4):
            for strength in (0,20,24,28,32,36,40,44):
                rule=(floor/100,gap/100,strength/100)
                m=score(data,rule)
                if max(m['near'],m['far'])>5: continue
                rank=(m['both'],m['right'],-m['wrong'],-m['near']-m['far'],
                      -strength,-gap,-floor)
                choices.append((rank,rule))
    return list(max(choices)[1])

def auc(pos,neg):
    # Pair all questions within a seed, not across random projections.
    a=pos[:,:,None]
    b=neg[:,None,:]
    return float(((a>b)+.5*(a==b)).mean())

def work(ev,rule):
    data=select_data(ev)
    results={}
    for name,params in [('base',[.32,.08,0]),('strict',rule)]:
        m=score(data,params)
        for form,offset in [('nearwording',60),('exact',0)]:
            d,y=data
            w=np.stack([np.zeros(40,int),np.arange(1,21).repeat(2)])
            other={k:np.concatenate((ev[k][:,w,TARGET+offset].reshape(5,80),a[:,80:]),1)
                   for k,a in d.items()}
            m[form]=score((other,y),params)['both']
        results[name]=m
    results['auc']={k:[auc(a[:,:40],a[:,i:i+20]) for i in (80,100)]
                    for k,a in data[0].items() if k!='ix'}
    return results

def frozen(dev=OUT/'ports'):
    # Public specification; no held-out input is encoded during this step.
    files=['transfer35.py','ROUTE-PLAN.md','ports35.py','route35.py',
           'network35.py','corpus35.py','metrics35.py','diagnose35.py','run35.py',
           'alternate/count35.py','frozen.npz','../30/results/projection.pt']
    rule=tune(read_ev(dev,'dual'))
    return dict(files={f:digest(ROOT/f) for f in files},held_out=FILES,seeds=list(SEEDS),
                methods=list(ALL),models={k:asdict(v) for k,v in CONFIG.items()},
                primary='dual',strict=rule,dev=work(read_ev(dev,'dual'),rule))

def assess(folder):
    # Paired 10-theme resamples describe sensitivity to dropping themes;
    # none of the 5 repetitions supplies additional independent text.
    def both(tag):
        pred=read_ev(folder,tag)['ix']
        w=np.stack([np.zeros(40,int),np.arange(1,21).repeat(2)])
        hit=(pred[:,w,TARGET+120]==TRUTH[:,w,TARGET]).all(1).reshape(5,10,4)
        return hit.mean((0,2))
    data=both('dual')
    rng=np.random.default_rng(35739)
    draw=rng.integers(0,10,size=(20000,10))
    def effect(x):
        d=x[draw].mean(1)
        return dict(mean=float(x.mean()),themes=x.tolist(),
                    sensitivity=np.quantile(d,[.025,.975]).tolist())
    return {k:effect(data if k=='dual' else data-both(k)) for k in
            ('dual','old_live','pair','fixed','nn512','counter','narrow')}

def evaluate(dev,folder,lock):
    result={'rule':lock['strict'],'notes':'Both and known out of 200, each false acceptance out of 100.'}
    for name,path in [('development',dev),('holdout',folder)]:
        row=work(read_ev(path,'dual'),lock['strict'])
        row['theme_differences']=assess(path)
        result[name]=row
    save(folder/'transfer.json',result)
    print(result['rule'])
    for name in ('development','holdout'):
        print(name,result[name]['base'],result[name]['strict'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('lock','run','audit','encode'))
    p.add_argument('--dev',type=Path,default=OUT/'ports')
    p.add_argument('--out',type=Path,default=OUT/'held')
    args=p.parse_args()
    lock=frozen(args.dev)
    manifest=OUT/'route-lock.json'
    if args.action=='lock':
        save(manifest,lock)
        print('Pre-transfer lock',digest(manifest),lock['strict'],lock['dev'])
    else:
        assert lock==json.loads(manifest.read_text()),'The sealed rule or implementation changed'
        if args.action=='encode':
            encode()
        else:
            if not CACHE.exists(): raise ValueError('Encode the held-out set after locking')
            suite(Fresh(),args.out,ALL,verify=args.action=='audit')
            evaluate(args.dev,args.out,lock)
