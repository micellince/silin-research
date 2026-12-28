"""Multiple ordinary futures. Evaluate distributional *readouts only*.

A representation and its one-step GRU forecaster are frozen first. Learn
unconditional densities of their innovations just for this family of events.
Neither the Gaussian, two-component density nor nearest-neighbour score can
change the encoder. These are not implementations of VJEPA or MDN-VJEPA.
"""
from world import T,A,train,background
from common import *
FINAL=(5011,5051,5087,5107,5147,5197,5227,5279)
AMP=1.45
WIDTH=.15
N=1024
def readings(r,n,model):
    x,_=background(r,n,T+1)
    dirs=r.choice([-1,1],(n,1))
    jitter=r.normal(0,WIDTH,(n,1))
    # Same population mean and variance for unimodal and bimodal increments.
    shifts={'two':dirs*AMP+jitter,'one':r.normal(size=(n,1))*np.hypot(AMP,WIDTH),
            'centre':jitter,'edge':dirs*AMP*.5+jitter,'far':dirs*3.4+jitter}
    clean=x[:,-1]
    hist=x[:,:-1]
    avg=hist[:,-8:,:3].mean(1)
    data={'known':{},'latent':{}}
    with torch.no_grad():
        # Prediction for time T is from t<T only. The target encoder sees
        # the last reading only when evaluating the newly arrived innovation.
        forecast=model.predict(torch.from_numpy(x))[2][:,-1]
        for name,delta in shifts.items():
            y=clean.copy()
            y[:,:3]+=delta*A[:,0]
            data['known'][name]=np.mean((y[:,:3]-avg)/A[:,0],1,keepdims=True).astype('d')
            data['latent'][name]=(model.ema(torch.from_numpy(y))-forecast).numpy().astype('d')
    return data
def normal(x,mu,cov):
    dx=x-mu
    return -.5*(np.sum((dx@np.linalg.inv(cov))*dx,axis=1)+
        np.linalg.slogdet(cov)[1]+x.shape[1]*np.log(2*np.pi))
def mix(params,t):
    return np.stack([np.log(p)+normal(t,m,c) for p,m,c in params],1)
def fit(x,k):
    cov=np.atleast_2d(np.cov(x.T))
    mid=x.mean(0)
    lam,axes=np.linalg.eigh(cov)
    starts=[np.zeros_like(mid)] if k==1 else [
        np.sqrt(lam[j])*axes[:,j]*.8 for j in range(x.shape[1])]
    top=-np.inf
    for d in starts:
        params=[(1/k,mid+(2*i-1)*d,cov) for i in range(k)]
        for _ in range(50 if k>1 else 1):
            joint=mix(params,x)
            post=np.exp(joint-np.logaddexp.reduce(joint,axis=1)[:,None])
            params=[]
            for col in post.T:
                w=col/col.sum()
                m=w@x
                c=((x-m)*w[:,None]).T@(x-m)+1e-4*np.eye(x.shape[1])
                params.append((col.mean(),m,c))
        score=np.logaddexp.reduce(mix(params,x),1).mean()
        if score>top:best=params;top=score
    return lambda t:-np.logaddexp.reduce(mix(best,t),1)
def neighbor(x):
    # Mean squared Euclidean distance to nearby exemplars after whitening.
    W=np.linalg.inv(np.linalg.cholesky(np.atleast_2d(np.cov(x.T))+.0001*np.eye(x.shape[1]))).T
    hist=x@W
    def score(t):
        def block(b):
            d=((b@W)**2).sum(1,keepdims=True)+(hist**2).sum(1)-2*(b@W)@hist.T
            return np.partition(d,23,axis=1)[:,:24].mean(1)
        return np.concatenate([block(t[i:i+96]) for i in range(0,len(t),96)])
    return score
def one(seed):
    model=train(True,seed,width=2)
    r=np.random.default_rng(seed+6100000)
    trainset,cal,test=[readings(r,n,model) for n in (2048,1024,N)]
    scores={}
    for rep in trainset:
        scores[rep]={}
        for family in ['one','two']:
            d=scores[rep][family]={}
            bank=trainset[rep][family]
            for method,f in [('gaussian',fit(bank,1)),('mixture',fit(bank,2)),('local',neighbor(bank))]:
                limit=np.quantile(f(cal[rep][family]),.95,method='higher')
                d[method]={k:np.mean(f(test[rep][k])>limit) for k in [family,'centre','edge','far']}
    return dict(seed=seed,scores=scores)
def main():
    o=parse()
    runs=[one(k) for k in (FINAL if o.split=='held' else SEEDS['dev'])]
    mean=agg([r['scores'] for r in runs])
    paired_delta={}
    for rep in mean:
        def v(m):return [r['scores'][rep]['two'][m]['centre'] for r in runs]
        paired_delta[rep]=paired(v('mixture'),v('gaussian'))
        for family in ('one','two'):
            for m,row in mean[rep][family].items():
                print(rep,family,m,*(round(v,3) for v in row.values()))
    emit(o.out/('futures-'+o.split+'.json'),dict(runs=runs,mean=mean,diff=paired_delta,n=N))
if __name__=='__main__':main()
