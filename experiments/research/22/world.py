"""A forecast is a hypothesis. No score in this file can alter the state of a Home.

Three redundant views of a slowly varying condition and three unrelated channels.
A value in a sensor is observed, not certified. Noise regimes and the cause of
the anomaly are not inputs to any predictor. Time in this simulation is event
time, a tick is a *fresh measurement*, never a repeated Guard poll.
"""
from common import *
import copy
from torch.nn import functional as F
D,H=6,16
T,K=32,6
VIEWS=('stable','spike','step','drift','broken','noisy','new_source')
# Two smooth latent inputs: all three meaningful sensors carry some information.
A=np.array([[1.,.15],[.83,-.32],[.65,.75]],dtype='f')
def background(rng,n,length,training=False):
    scales=rng.choice([.075,.19,.52],size=(n,1,1))
    state=np.broadcast_to(rng.normal(size=(n,1,2)),(n,length,2)).copy()
    if training:
        # Vary state within training sequences, do not supply transition labels.
        state += np.cumsum(rng.normal(size=state.shape)*(rng.random((n,length,1))<.083),axis=1)
    state+=np.cumsum(rng.normal(0,.023,state.shape),axis=1)
    signal=state@A.T+rng.normal(size=(n,length,3))*scales
    distract=rng.normal(size=(n,length,3))*rng.choice([.2,1.,2.1],size=(n,1,1))
    return np.concatenate([signal,distract],axis=-1).astype('f'),scales.ravel()
def paired_worlds(seed,n):
    rng=np.random.default_rng(seed)
    x,sigma=background(rng,n,T+K)
    change=rng.uniform(.38,1.25,(n,1))*rng.choice([-1.,1.],size=(n,1))
    delta=(change*A[:,0])[:,None,:]
    worlds={kind:x.copy() for kind in VIEWS}
    worlds['spike'][:,T:T+1,:3]+=delta
    worlds['step'][:,T:,:3]+=delta
    worlds['drift'][:,T:,:3]+=np.linspace(1/K,1,K)[None,:,None]*delta
    worlds['broken'][:,T:,0:1]+=delta[:,:,:1]*2.
    worlds['noisy'][:,T:,3:]+=rng.normal(size=(n,K,3))*4.
    worlds['new_source'][:,T:,:3]+=rng.normal(size=(n,K,3))*.68
    assert np.array_equal(worlds['spike'][:,:T+1],worlds['step'][:,:T+1])
    return worlds,sigma
class Predictor(nn.Module):
    """GRU predicts the next observation, or an EMA encoder of it (JEPA-like).

    One-step latent prediction with a variance floor and covariance penalty on
    the online representation. Target weights move only via EMA. No clinical
    or language data, no error labels, no labels for the physical channels.
    """
    def __init__(self,latent=True,width=4):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(D,H),nn.SiLU(),nn.Linear(H,width)) if latent else nn.Identity()
        self.ema=copy.deepcopy(self.enc).requires_grad_(False)
        d=width if latent else D
        self.cell=nn.GRU(d,H,batch_first=True)
        self.head=nn.Linear(H,d)
    def predict(self,x):
        z=self.enc(x)
        pred=self.head(self.cell(z[:,:-1])[0])
        return z,self.ema(x)[:,1:],pred
def train(learned,seed,steps=420,width=4):
    setup(seed)
    model=Predictor(learned,width)
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    rng=np.random.default_rng(seed+800000)
    for step in range(steps):
        x=torch.from_numpy(background(rng,64,28,True)[0])
        z,target,pred=model.predict(x)
        loss=F.smooth_l1_loss(pred[:,5:],target[:,5:])
        if learned:
            w=z.flatten(0,1); w=w-w.mean(0)
            cov=w.T@w/len(w)
            off=cov-torch.diag(cov.diag())
            loss=loss+1.6*F.relu(.73-torch.sqrt(cov.diag()+1e-4)).mean()+.05*off.square().sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        with torch.no_grad():
            for a,b in zip(model.ema.parameters(),model.enc.parameters()):
                a.lerp_(b,.025)
    return model.eval()
def metrics(model,x):
    with torch.no_grad():
        z,target,pred=model.predict(torch.from_numpy(x))
        y=target[:,7:].numpy()
        p=pred[:,7:].numpy()
    cov=np.cov(y.reshape(-1,y.shape[-1]).T)
    energy=np.linalg.eigvalsh(cov).clip(min=1e-12)
    f=energy/energy.sum()
    return dict(params=params(model),rank=np.exp(-np.sum(f*np.log(f))),minstd=np.sqrt(np.diag(cov)).min(),
                r2=1-((y-p)**2).sum()/((y-y.mean((0,1)))**2).sum(),
                paired_mse=((y-p)**2).mean(),shuffled_mse=((np.roll(y,1,axis=0)-p)**2).mean())
def residuals(x,models):
    """Forecast from the prefix strictly before observation t. The physical
    baseline knows that the first three sensors triangulate one condition.
    It is a separate comparator, not a feature fed to the neural methods."""
    x=x.astype('f')
    avg=x.cumsum(1,dtype='d')
    # Sliding 8-step forecast, updated after each fresh observation.
    pred=(avg[:,7:-1]-np.concatenate((np.zeros_like(avg[:,:1]),avg[:,:-9]),1))/8
    ref=x[:,8:]-pred
    yield 'mean',ref
    yield 'median',np.median(ref[:,:,:3]/A[None,None,:,0],axis=2,keepdims=True)
    with torch.no_grad():
        for name,model in models.items():
            _,y,p=model.predict(torch.from_numpy(x))
            yield name,(y-p)[:,7:].numpy().astype('d')
def anchored(x,models):
    """Keep the slow reference separate. Use the last knowable pre-change
    forecast as a no-change anchor. This is a windowed *test*, not a claim
    that a live agent can know where a change starts. Test sliding windows
    separately. Source triangulation is explicitly a privileged prior.
    """
    x=x.astype('f')
    pred=x[:,T-8:T].mean(1,keepdims=True,dtype='d')
    yield 'mean',x[:,T:]-pred
    yield 'median',np.median((x[:,T:,:3]-pred[:,:,:3])/A[None,None,:,0],axis=2,keepdims=True)
    with torch.no_grad():
        for tag,model in models.items():
            _,y,p=model.predict(torch.from_numpy(x))
            yield tag,(y[:,T-1:]-p[:,T-1:T]).numpy().astype('d')
def score_series(x,models):
    fixed=dict(anchored(x,models))

    for tag,r in residuals(x,models):
        # Freeze this reference at the end of the warm-up window. Calibrate
        # using its own past prediction misses only. Do not normalise with
        # future data or let the first anomaly instantly raise its own variance.
        past=r[:,:T-8]
        recent=r[:,T-8:]
        var=(past**2).mean(1,keepdims=True)
        var=np.maximum(var,0.001)
        cov=np.einsum('nti,ntj->nij',past,past)/past.shape[1]
        cov=.8*cov+.2*np.eye(var.shape[-1])*var+np.eye(var.shape[-1])*.001
        inv=np.linalg.inv(cov)
        # A separate check proposed after observing the development split.
        # Require persistence without rewarding repeated copies of a single
        # reading. At least two observations in a three-sample causal window
        # must agree on direction, independently for each channel.
        for rule,source in [('confirm',recent),('anchor',fixed[tag])]:
            z=np.zeros_like(source)
            z[:,2:]=np.median(np.lib.stride_tricks.sliding_window_view(source,3,axis=1),axis=-1)
            yield tag+'/raw/'+rule,(z**2).mean(-1)
            if tag=='mean':
                # Same-sign, independent channel check. A single broken
                # measurement cannot count as three new observations.
                u=z[:,:,:3]/np.sqrt(var[:,:,:3])
                yield 'votes/scaled/'+rule,np.median(u,axis=-1)**2
                yield 'all/scaled/'+rule,np.where((u.min(2)*u.max(2))>0,np.abs(u).min(2)**2,0.)
            yield tag+'/scaled/'+rule,(z**2/var).mean(-1)
            if tag!='median':
                yield tag+'/cov/'+rule,np.einsum('nti,nij,ntj->nt',z,inv,z)/z.shape[-1]
        for rule,v in [('instant',recent),('persist',recent.cumsum(axis=1)/np.sqrt(np.arange(1,K+1))[None,:,None])]:
            yield tag+'/raw/'+rule,(v**2).mean(-1)
            yield tag+'/scaled/'+rule,(v**2/var).mean(-1)
            if tag!='median':
                yield tag+'/cov/'+rule,np.einsum('nti,nij,ntj->nt',v,inv,v)/v.shape[-1]
def score_worlds(worlds,models,subset=VIEWS):
    # Process variants separately, including twin events that must have
    # identical scores at t0. Models are frozen and never share hidden states.
    return {v:dict(score_series(worlds[v],models)) for v in subset}
def experiment(seed,trace=False,n=768):
    models={'gru':train(False,seed),'latent':train(True,seed),'bottleneck':train(True,seed,width=2)}
    s=background(np.random.default_rng(500000+seed),512,T+K,True)[0]
    about={name:metrics(model,s) for name,model in models.items()}
    cal,_=paired_worlds(seed+900000,n)
    calibration=score_worlds(cal,models,('stable','spike'))
    cases,noise=paired_worlds(seed+1100000,n)
    scores=score_worlds(cases,models)
    rows={}
    for name in calibration['stable']:
        # Equal 5% window false alarm budget on independent calibration
        # mixtures. Observing any tick over the threshold counts as an alert.
        ref=np.concatenate([calibration[k][name].max(1) for k in ('stable','spike')])
        cut=np.quantile(ref,.95,method='higher')
        assert np.allclose(scores['spike'][name][:,0],scores['step'][name][:,0],atol=1e-7)
        alerts={k:(scores[k][name]>cut) for k in VIEWS}
        rates={k:a.any(1).mean() for k,a in alerts.items()}
        fired=alerts['step']
        d=dict(rates,threshold=cut,atFirst=fired[:,0].mean(),byThree=fired[:,:3].any(1).mean(),
               falseMean=(rates['spike']+rates['stable'])/2,
               delayIncMiss=np.where(fired.any(1),np.argmax(fired,axis=1)+1,K+1).mean(),
               stepQuiet=fired[noise<.1].any(1).mean(),stepLoud=fired[noise>.4].any(1).mean())
        rows[name]=d
    example={}
    if trace:
        # Same event across every chart. Chosen by index before inspecting outcomes.
        for v in VIEWS:
            example[v]={'index':0,'noise':noise[0],'readings':cases[v][0],
                        'scores':{name:scores[v][name][0]/rows[name]['threshold'] for name in rows}}
    return {'seed':seed,'models':about,'rows':rows},example
def main():
    opt=parse()
    files=[]
    for i,seed in enumerate(SEEDS[opt.split]):
        row,example=experiment(seed,i==0)
        if example:emit(opt.out/('world-'+opt.split+'-example.json'),example)
        files.append(row)
        print('done',seed,flush=True)
    tests={}
    for a,b in [('latent/scaled/persist','latent/raw/persist'),('latent/cov/persist','latent/scaled/persist'),
                ('latent/scaled/persist','gru/scaled/persist'),('latent/scaled/persist','median/scaled/persist'),
                ('median/scaled/persist','median/scaled/instant'),
                ('latent/scaled/anchor','latent/raw/anchor'),('latent/scaled/anchor','latent/scaled/confirm'),
                ('latent/scaled/anchor','gru/scaled/anchor'),('latent/scaled/anchor','mean/scaled/anchor'),
                ('median/scaled/anchor','median/raw/anchor'),('median/scaled/anchor','latent/scaled/anchor'),('bottleneck/scaled/anchor','latent/scaled/anchor'),
                ('bottleneck/scaled/anchor','bottleneck/raw/anchor'),('bottleneck/scaled/anchor','median/scaled/anchor'),('votes/scaled/anchor','median/scaled/anchor'),('all/scaled/anchor','votes/scaled/anchor')]:
        tests[a+' vs '+b]={k:paired([r['rows'][a][k] for r in files],[r['rows'][b][k] for r in files])
                         for k in ('step','falseMean','drift','broken','noisy','new_source')}
    out={'config':{'nPerCase':768,'calibrationN':1536,'T':T,'K':K,'budget':.05},
         'runs':files,'mean':agg([{k:r[k] for k in ('models','rows')} for r in files]),'diff':tests}
    emit(opt.out/('world-'+opt.split+'.json'),out)
    for k,d in out['mean']['rows'].items():
        print(k,' '.join(f'{d[t]:.3f}' for t in ('falseMean','step','drift','broken','noisy','new_source')))
if __name__=='__main__':main()


