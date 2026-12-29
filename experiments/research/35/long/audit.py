"""Rebuild paired measures from integer choices and distance counts."""
import csv,io
from run import (HERE,ROOT,R,keys,np,SEEDS,TAGS,READ,BANKS,STEPS,ARMS,FOCUS,PAIR,
                 QUERIES,histories,catalog,json,digest)
from corpus35 import NAMES

def prefix(order,n):
    return (np.arange(n)+(100 if order=='BABA' else 0))%200

def check(z):
    for path,sha in json.loads((HERE/'inputs.json').read_text())['files'].items():
        assert digest(R/path)==sha,path
    for name,expected in dict(seeds=SEEDS,models=TAGS,reads=READ,banks=BANKS,
                              keys=np.array(list(keys())),reply_id=catalog()[1]).items():
        assert np.array_equal(z[name],expected),name
    assert z['ix'].shape==(2,5,21,2,2,21,120)
    assert z['gate'].shape==z['gap'].shape==(2,5,21,2,2,2,120)
    assert z['A'].shape==z['B'].shape==(2,5,21,2,20,120)
    assert z['new'].shape==(2,5,21,2,42)
    assert z['A'].max()<=1024 and z['B'].max()<=256
    assert np.isfinite(z['gap']).all() and (z['gap'][z['gate']]>=.08).all()
    for k in ('B','ix','gate','gap','new'):
        assert np.array_equal(z[k][1,:,:,0],z[k][1,:,:,1])
    for j,(order,arm,n) in enumerate(keys()):
        seq=prefix(order,n)
        allowed=set(range(-1,60))|set(z['reply_id'][seq])
        a,b=z['ix'][:,:,j,:,0],z['ix'][:,:,j,:,1]
        assert set(np.unique(a))<=set(range(-1,60))
        assert set(np.unique(b))<=allowed and ((a==b)|(b>=60)|(b==-1)).all()
        assert set(np.unique(z['new'][:,:,j]))<=allowed|{-2}
        assert ((z['new'][:,:,j]!=-2)==np.isin(z['unique'],seq)).all()
        if n==0:
            for k in ('ix','gate','gap'):
                assert np.array_equal(z[k][:,:,0,:,0],z[k][:,:,0,:,1])
        if arm=='flow':
            for k in ('A','B'):
                assert np.array_equal(z[k][:,:,j,1],z[k][:,:,0,1])
            for k in ('ix','gate','gap'):
                assert np.array_equal(z[k][:,:,j,1,0],z[k][:,:,0,1,0])
    for m,model in enumerate(TAGS):
        path=ROOT/'results/ports'/(model+'.npz')
        if not path.exists():
            print('Optional zero reference missing:',model)
            continue
        with np.load(path,allow_pickle=False) as ref:
            for k in ('A','B'):
                assert np.array_equal(z[k][m,:,0,0],ref[k][:,0][:,:,QUERIES])
            assert np.array_equal(z['ix'][m,:,0,0,0],ref['ix'][:,:21][:,:,QUERIES])
            gap=ref['gap'][:,:21][:,:,QUERIES][:,FOCUS[0],FOCUS[1]]
            top=ref['top'][:,:21][:,:,QUERIES][:,FOCUS[0],FOCUS[1]]
            assert np.allclose(z['gap'][m,:,0,0,0],gap,atol=2e-6,rtol=0)
            assert np.array_equal(z['gate'][m,:,0,0,0],(top>=.32)&(gap>=.08))
        print(model,'zero point matches primary warm A/B, 21 worlds, gates and margins')

def pct(a):
    return round(float(np.mean(a))*100,6) if np.size(a) else ''

def write(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    out=HERE/name
    if out.exists(): assert out.read_text()==buf.getvalue()
    else:
        with out.open('x') as f: f.write(buf.getvalue())
    print(name,len(rows))

def locate(d):
    mx=d==d.max(-2,keepdims=True)
    return mx[:,:,PAIR,np.arange(120)]/mx.sum(-2)

def score(z):
    gold=np.stack([histories(s)[1][:21] for s in SEEDS])[:,:,QUERIES%60]
    truth=gold[:,FOCUS[0],FOCUS[1]]
    assert (truth[:,0]!=truth[:,1]).all()
    unrelated=(np.arange(20)[:,None]!=PAIR)
    rows,newrows=[],[]
    for m,model in enumerate(TAGS):
        for arm,n in [('base',0)]+[(a,i) for a in ARMS for i in STEPS]:
            ids=[j for j,(_,a,i) in enumerate(keys()) if a==arm and i==n]
            sizes=[60+len(set(z['reply_id'][prefix(z['keys'][j,0],n)])) for j in ids]
            for r,read in enumerate(READ):
                def take(k):
                    return z[k][m][:,ids,r]
                cond=dict(model=model,arm=arm,step=n,read=read)
                A,B=locate(take('A')),locate(take('B'))
                new=take('new')
                seen=new!=-2
                assert seen.sum(-1).min()==seen.sum(-1).max()
                newrows.append(dict(**cond,seen=seen.sum(-1).min(),
                    hit=pct((new==z['reply_id'][z['unique']])[seen])))
                base=z['ix'][m,:,0,r,0][:,FOCUS[0],FOCUS[1]]
                start=(base==truth).all(-2)[:,None]
                for b,bank in enumerate(BANKS):
                    ix=take('ix')[:,:,b]
                    target=ix[:,:,FOCUS[0],FOCUS[1]]
                    hit=target==truth[:,None]
                    both=hit.all(-2)
                    gated=(hit & take('gate')[:,:,b]).all(-2)
                    if b==0:
                        fixed,fixed_gate=both,gated
                    assert not (both & ~fixed).any() and not (gated & ~fixed_gate).any()
                    spill=((ix[:,:,1:]!=ix[:,:,:1]) & unrelated).sum(-2)/19
                    for i,name in enumerate(NAMES):
                        p=slice(i*40,(i+1)*40)
                        keep=np.broadcast_to(start[...,p],both[...,p].shape)
                        byseed=both[...,p].mean((1,2))
                        rows.append(dict(**cond,bank=bank,min_size=min(sizes) if b else 60,
                            max_size=max(sizes) if b else 60,style=name,
                            A=pct(A[...,p]),B=pct(B[...,p]),hit=pct(hit[...,p]),
                            both=pct(both[...,p]),gate2=pct(gated[...,p]),kept=pct(both[...,p][keep]),
                            spill=pct(spill[...,p]),new_wins=pct(target[...,p]>=60),
                            lost=pct((fixed & ~both)[...,p]),lost_gate=pct((fixed_gate & ~gated)[...,p]),
                            gap=round(float(take('gap')[:,:,b,:,p].mean()),6),
                            both_min=pct(byseed.min()),both_max=pct(byseed.max())))
    write('old.csv',rows)
    write('new.csv',newrows)

if __name__=='__main__':
    with np.load(HERE/'evidence.npz',allow_pickle=False) as f: data=dict(f)
    check(data)
    score(data)
