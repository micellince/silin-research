"""Exploratory equal-budget probe. Sample identical sites in old reference and new test."""
from run34 import np, unpack, OUT, write, json
from measure34 import shape, score

def run():
    report={}
    for n in (9,16,32,64):
        with np.load(OUT/f'g{n}_42.npz') as z:
            proto=shape(unpack(z['ref'],n)).sum(-2,dtype=np.float64)
            x=shape(unpack(z['new'],n))
        rng=np.random.default_rng(34081)
        for count in (81,256,1024,4096):
            if count>n*n:
                continue
            results=[]
            for _ in range(1 if count==n*n else 32):
                idx=rng.choice(n*n,count,replace=False)
                a=np.take(proto,idx,axis=-1)
                q=np.take(x,idx,axis=-1)
                u,v=a.transpose(2,1,0,3),q.transpose(2,1,0,3,4)
                results.append([score(p,y)['rate'] for p,y in
                                [(a,q),(u,v),(a[::-1],q),(u[::-1],v)]])
            key=f'n{n}_read{count}'
            avg=np.mean(results,axis=0)
            report[key]=dict(means=avg.tolist(),repeats=results)
            print(key,*np.round(100*avg,2))
    p=OUT/'width.json'
    if p.exists():
        assert json.loads(p.read_text())==report
    else:
        write(p,report)

if __name__=='__main__':
    run()
