"""Independent re-counting and checks. No internet, no writes to models or results."""
import json, sys
from pathlib import Path
import hashlib
import numpy as np
from corpus import build,check
HERE=Path(__file__).resolve().parent
out=HERE/'results'
def read(name):return json.loads((out/name).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    data=build();check(data);assert data==json.loads((HERE/'corpus.json').read_text())
    for s,v in read('lock.json').items():assert sha(HERE/s)==v,s
    for entry in (out/'pretest.sha256').read_text().splitlines():
        digest,p=entry.split();assert digest==sha(HERE/p),p
    bank=read('bank.json');res=read('results.json');dev=read('dev.json')
    assert len(set(bank))==42
    gold=np.asarray([[bank.index(m+f"{r['gold'][0]:02d} · "+data[m][r['gold'][0]-1]['user'])
             if r['gold'] else -1 for r in data[m][80:]] for m in 'AB'])
    assert ((gold>=0).sum(1)==16).all()
    z=np.load(out/'scores.npz')
    assert set(z.files)==set(res)
    for name,s in res.items():
        a=z[name].reshape(5,2,20,-1)
        assert np.isfinite(a).all()
        pred=np.argsort(-a,kind='stable',axis=-1)
        gt=np.broadcast_to(gold,pred.shape[:-1])
        ranks=(gt[...,None]==pred).argmax(-1)+1
        abstain=a.max(-1)<np.array(dev.get(name,dev['F'])['cut'])[:,None,None]
        known=gt>=0
        pair=(ranks==1).all(1)[:,gold[0]>=0]
        m={'r1':(ranks[known]==1).mean(),'r3':(ranks[known]<=3).mean(),
           'mrr':(1./ranks[known]).mean(),'pair':pair.mean(),'reject':abstain[~known].mean(),
           'acc':np.where(known,(ranks==1)&~abstain,abstain).mean(),
           'covered':(~abstain[known]).mean()}
        for k,x in m.items():assert abs(s['avg'][k]-x)<1e-6,(name,k)
    assert np.array_equal(z['swapBoth'],z['F'][np.arange(10)^1])
    v=read('frames.json');assert len(v['summary'])==len(res)
    for j,m in enumerate('AB'):
        for i,r in enumerate(v['rows'][m]):
            assert r['steps'][2]==r['after']
            if i<80:continue
            assert r['before']==v['rows'][m][80]['before']
            assert r['input']==v['rows']['B'][i]['input']
            assert abs(z['F'][j,i-80].max()-r['top'][0]['score'])<1e-6
    print('PASS: hashes, 42 facts, 32 score matrices, paired swaps, 200 traces and frozen-state tests.')
def deeper():
    import torch as t
    from score import Data,restore,replay,branches,collect,doubled,Net,SPEC,fit
    d=Data()
    with t.inference_mode():
        n=restore('F')
        h,_=replay(n,d)
        ix=list(range(80,100));o=collect(branches(n,d,h,ix))
        d.code[:,80:,1].zero_();d.z[:,80:,1].fill_(1234)
        rev=collect(branches(n,d,h,ix[::-1])).flip(1)
        assert t.equal(o,rev)
        assert (n.nb!=144).sum().item()==2916
        assert t.equal(n.w[0,...][n.nb==144],Net(SPEC['F']).w[0,...][n.nb==144])
    # The full independent initialization and training of F must reproduce stored weights.
    d=Data()
    q=Net(SPEC['F']);fit(d,'F',q)
    err=max(float((a.detach()-b.detach()).abs().max()) for a,b in zip(q.parameters(),n.parameters()))
    print('F replay max weight difference',err)
    assert err<1.e-5
    print('PASS: independent test order, no blind reply input, padding weights, full training replay.')
if __name__=='__main__':
    verify()
    if '--full' in sys.argv: deeper()
