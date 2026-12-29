"""Check overlap with 35's independent scoring path and reconstruct two CSVs."""
import csv,io
from delay import (np, R, ROOT, HERE, NAMES, SEEDS, TAGS, ARMS, STEPS, digest,
                   json, keys, PAIR, QUERIES, histories)

def certify(data):
    assert list(data['models'])==list(TAGS) and list(data['seeds'])==list(SEEDS)
    assert list(data['reads'])==['cold','warm'] and np.array_equal(data['keys'],np.array(list(keys())))
    files=json.loads((HERE/'inputs.json').read_text())['files']
    for name,h in files.items():
        assert digest(R/name)==h,name
    assert data['delta'].shape==(2,5,31,2,20,120)
    assert data['delta'].max()<=1024 and data['spill'].max()<=19
    assert data['new'].shape==(2,5,31,2,42) and data['gate'].shape==data['ix'].shape==(2,5,31,2,2,120)
    for k,n in [('new',42),('ix',60)]:
        assert data[k].min()>=-1 and data[k].max()<n
    assert not (data['gate'] & (data['ix']==-1)).any()
    for k in ('delta','ix','gate','spill','new'):
        for j,(_,arm,_) in enumerate(keys()):
            if arm=='flow':
                assert np.array_equal(data[k][:,:,j,0],data[k][:,:,0,0])
    for m,tag in enumerate(TAGS):
        path=ROOT/'results/evidence'/(tag+'.npz')
        if not path.exists():
            print('Skipped absent optional mainline evidence:',tag)
            continue
        with np.load(path,allow_pickle=False) as ref:
            for r,prefix in enumerate(('','warm_')):
                assert np.array_equal(data['delta'][m,:,0,r],ref[prefix+'A'][:,0][:,:,QUERIES])
                ix,top,gap=[ref[prefix+k][:,:21][:,:,QUERIES] for k in ('ix','top','gap')]
                focus=(slice(None),np.stack([PAIR*0,PAIR+1]),np.arange(120))
                assert np.array_equal(data['ix'][m,:,0,r],ix[focus])
                assert np.array_equal(data['gate'][m,:,0,r],((top>=.32)&(gap>=.08)&(ix>=0))[focus])
                spill=((ix[:,1:]!=ix[:,:1]) & (np.arange(20)[:,None]!=PAIR)).sum(1)
                assert np.array_equal(data['spill'][m,:,0,r],spill)
        print(tag,'zero point matches mainline evidence exactly (cold and warm)')

def csv_out(name,rows):
    buf=io.StringIO()
    out=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    path=HERE/name
    if path.exists():
        assert buf.getvalue()==path.read_text(),path
    else:
        with path.open('x',encoding='utf8') as f:
            f.write(buf.getvalue())

def pct(a):
    return round(float(np.mean(a))*100,6) if a.size else ''

def report(data):
    rows=[]
    extra=[]
    gold=np.stack([histories(s)[1][:21] for s in SEEDS])[:,:,QUERIES%60]
    actual=gold[:,np.stack([PAIR*0,PAIR+1]),np.arange(120)]
    assert np.all(actual[:,0]!=actual[:,1])
    for m,tag in enumerate(TAGS):
        for arm,n in [('base',0)]+[(a,n) for a in ARMS for n in STEPS]:
            j=[i for i,(_,a,k) in enumerate(keys()) if a==arm and n==k]
            seen=np.stack([((data['unique']-(100 if data['keys'][i,0]=='BABA' else 0))%200)<n for i in j])
            assert seen.sum(1).min()==seen.sum(1).max()
            for r,kind in enumerate(data['reads']):
                names=dict(model=tag,arm=arm,step=n,read=kind)
                def take(k):
                    return data[k][m][:,j,r]  # seed, schedule, ...
                novel=take('new')==np.arange(42)
                extra.append(dict(**names,seen=int(seen[0].sum()),seen_hit=pct(novel[:,seen]),
                                  unseen_hit=pct(novel[:,~seen]),total_hit=pct(novel)))
                dist=take('delta').astype('int32')
                hit=take('ix')==actual[:,None]
                start=(data['ix'][m,:,0,r]==actual).all(-2)[:,None,:]
                best=dist==dist.max(-2,keepdims=True)
                matches=best[:,:,PAIR,np.arange(120)]/best.sum(-2)
                self_d=dist[:,:,PAIR,np.arange(120)]
                near=dist[:,:,PAIR^1,np.arange(120)]
                far=(dist.sum(-2)-self_d-near)/18
                for i,style in enumerate(NAMES):
                    p=slice(40*i,40*(i+1))
                    loc=matches[...,p]
                    both=hit.all(-2)[...,p]
                    baseline=np.broadcast_to(start[...,p],both.shape)
                    rows.append(dict(**names,style=style,local=pct(loc),target=pct(self_d[...,p]/1024),
                        near=pct(near[...,p]/1024),far=pct(far[...,p]/1024),single=pct(hit[...,p]),
                        both=pct(both),both_gate=pct((hit & take('gate')).all(-2)[...,p]),
                        spill=pct(take('spill')[...,p]/19),
                        kept=pct(both[baseline]),gained=pct(both & ~baseline),
                        local_min=pct(loc.mean((1,2)).min()),local_max=pct(loc.mean((1,2)).max()),
                        both_min=pct(both.mean((1,2)).min()),both_max=pct(both.mean((1,2)).max())))
    csv_out('old.csv',rows)
    csv_out('new.csv',extra)
    print('Verified',len(rows),'old and',len(extra),'new rows (percent).')

if __name__=='__main__':
    with np.load(HERE/'evidence.npz',allow_pickle=False) as z:
        data=dict(z)
    certify(data)
    report(data)
