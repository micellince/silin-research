"""Local, read-only silin.memory demonstration using only the synthetic bank.
A/B are two fictional participants. This intentionally exposes a joint *test*
bank. It must never be pointed at real shared or private archives.
"""
from score import *
import argparse

def one(net,index):
    """Detach one trained instance, so the benchmark never runs a 10-way batch."""
    for _,p in net.named_parameters():
        p.data=p.data[index:index+1].clone()
    return net

class Memory:
    def __init__(self,d,enc,side='A',seed=19,name='F'):
        self.d=d
        self.enc=enc
        self.index=SEEDS.index(seed)*2+'AB'.index(side)
        model=restore(name)
        self.h=replay(model,d)[0][self.index:self.index+1].clone().contiguous()
        self.model=one(model,self.index)
        self.cut=json.loads((OUT/'dev.json').read_text())[name]['cut'][SEEDS.index(seed)]
        self.bank=unit(d.keys if model.hard else d.lookup['z'])

    @t.inference_mode()
    def query(self,text,timing=False):
        now=time.perf_counter_ns
        t0=now()
        x=self.enc(text)
        t1=now()
        z=self.d.project(x).unsqueeze(0)
        if self.model.hard:z=tri(z)
        t2=now()
        _,_,key,_=step(self.model,self.h,z)
        t3=now()
        scores=unit(key[0])@self.bank.T
        idx=t.argsort(scores,descending=True,stable=True)[:3].tolist()
        result=dict(abstain=float(scores[idx[0]])<self.cut,top=[
            dict(id=j,text=self.d.bank_text(j),score=float(scores[j])) for j in idx])
        t4=now()
        if timing:return result,np.array([t1-t0,t2-t1,t3-t2,t4-t3,t4-t0])/1e6
        return result

def inspect():
    p=argparse.ArgumentParser()
    p.add_argument('question');p.add_argument('--side',choices=['A','B'],default='A')
    args=p.parse_args()
    with t.inference_mode():
        m=Memory(Data(),Encoder(),side=args.side)
        r=m.query(args.question)
        print('留空。以下仅为被拒绝的候选' if r['abstain'] else '候选原文')
        for entry in r['top']:print('%+.3f'%entry['score'],entry['text'])

def stats(a):
    return dict(zip(['p50','p95','p99','max'],np.percentile(a,[50,95,99,100]).tolist()))

@t.inference_mode()
def bench():
    d=Data();start=time.perf_counter();enc=Encoder()
    loaded=time.perf_counter()
    enc(d.rows[0][80]['user'])
    times={'load_ms':1000*(loaded-start),'first_encoding_ms':1000*(time.perf_counter()-loaded)}
    raw={};res={}
    for name in ['D','E2','F','E5','F7']:
        m=Memory(d,enc,name=name)
        old=m.h.clone()
        queries=[r['user'] for r in d.rows[0][80:]]
        with np.load(OUT/'scores.npz') as archive:actual=archive[name][0]
        for j,q in enumerate(queries):
            answer=m.query(q)
            assert answer['top'][0]['id']==int(actual[j].argmax())
            assert abs(answer['top'][0]['score']-actual[j].max())<1e-5
        for i in range(40):m.query(queries[i%20])
        raw[name]=np.stack([m.query(queries[j],True)[1] for j in np.random.default_rng(5).permutation(np.tile(np.arange(20),25))])
        assert t.equal(m.h,old)
        res[name]={k:stats(v) for k,v in zip(['bge','pca','core','lookup','total'],raw[name].T)}
        print(name,res[name],flush=True)
    save('latency.json',dict(cold=times,ms=res))
    np.savez_compressed(OUT/'latency.npz',**raw)

if __name__=='__main__':
    if sys.argv[1:]==['--bench']:bench()
    else:inspect()
