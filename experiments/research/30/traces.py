"""Generate order-reversal traces for the first predeclared subject and seed."""
from challenge import initial, held_material, extras, OK, FILL, check_lock, Data, t, unit, N, OUT, ROOT, LAGS
import json
import numpy as np


def bits(v):
    return ''.join('m0p'[int(x)+1] for x in v)


def trace():
    check_lock()
    d=Data()
    items=held_material(d)
    extra=extras(d)
    net,h,_=initial(d,'full')
    model=net.subset([0])
    series=json.loads((ROOT/'heldout.json').read_text())
    stored=np.load(OUT/'challenge_scores.npz')
    n=len(series)
    with t.no_grad():
        pairs=items[:,:2]
        order=t.cat((pairs,pairs.flip(1)),0)
        cur=h[:1].expand(1,2*n,N)
        for i in (0,1):
            cur=model.observe(cur,order[None,:,i],extra[OK].expand_as(cur))
        q=items[:,2:].repeat(2,1,1).reshape(1,-1,N)
        for lag in range(max(LAGS)+1):
            if lag in LAGS:
                past=cur.repeat_interleave(2,1)
                z,p,c=model.query(past,q)
                states=[v.reshape(2,n,2,N) for v in (past,z,p,c)]
                s=(unit(states[-1]).unsqueeze(3)*unit(pairs)[None,:,None,:,:]).sum(-1)
                assert np.allclose(s.numpy(),stored['full_'+str(lag)][0],atol=1e-6)
                for i,row in enumerate(series):
                    row[str(lag)]=[[dict(m=[bits(k[j,i,r]) for k in states],
                                         v=[round(float(a),7) for a in s[j,i,r]])
                                     for j in (0,1)] for r in (0,1)]
            if lag<len(FILL):
                u,v=FILL[lag]
                cur=model.observe(cur,extra[u].expand_as(cur),extra[v].expand_as(cur))
    return series


if __name__=='__main__':
    series=trace()
    (OUT/'traces.json').write_text(json.dumps(series,ensure_ascii=False,separators=(',',':')))
    for i,row in enumerate(series):
        print(i+1,row['choices'][0],''.join(str(int(np.argmax(e['v']))) for g in row['0'] for e in g))
