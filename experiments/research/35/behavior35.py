"""Single-individual invariants. Independent of accuracy or favorable seeds."""
import tempfile, argparse, statistics, time
from corpus35 import (t,np,ROOT,OUT,SEEDS,TARGET,IX,Path,json,save,pack,
                      Bank,histories,unpack,texts,digest)
from network35 import Network,Circuit,Spec,normalize
from route35 import build,Dual
from overlap35 import make,Regularized
from demo35 import InputProjection,encoder,memory,person,show

def unchanged(a,b):
    assert a.turn==b.turn and a.spec==b.spec
    for k in ('m','weights','decoder','P'):
        if hasattr(a,k): assert t.equal(getattr(a,k),getattr(b,k)),k

def check(model,code):
    # Prior to commitment, previews must be read-only even with repeated calls.
    h=histories(model.c.seed)[0][0]
    for q,r in h[:48]: model.observe(code[q].view(1,1,-1),code[220+r].view(1,1,-1))
    ref=model.clone()
    query=code[TARGET+120].unsqueeze(0)
    catalog,perm=memory(model,code)
    a=model.ask(query,catalog)
    empty=model.ask(query,catalog[:0])
    mirror=model.ask(query,catalog.flip(0))
    assert t.equal(a.A,empty.A) and t.equal(a.B,empty.B)
    assert t.equal(a.A,mirror.A) and t.equal(a.B,mirror.B)
    assert t.allclose(a.scores,mirror.scores.flip(-1),atol=3.e-6,rtol=0)
    assert (empty.choice==-1).all() and a.scores.shape==(1,40,60)
    assert set(t.unique(a.A).tolist())<={-1.,0.,1.}
    assert set(t.unique(a.B).tolist())<={-1.,0.,1.}
    dup=model.ask(query,catalog[:1].repeat(2,1))
    assert (dup.choice==-1).all()
    model.ask(query,catalog,cold=True)
    unchanged(model,ref)
    twin=model.clone()
    x=code[1].view(1,1,-1)
    expected=ref.predict(x).A
    observed=twin.observe(x,code[221].view(1,1,-1))
    sibling=model.clone()
    other=sibling.observe(x,code[222].view(1,1,-1))
    assert t.equal(observed['forecast'],expected) and t.equal(other['forecast'],expected)
    assert not t.equal(observed['actual'],other['actual'])
    assert not t.equal(twin.weights,sibling.weights)
    broken=t.full_like(x,.20)
    for bad in (broken,x[:,:,:-1],x.float()+float('nan')):
        try: model.observe(x,bad)
        except ValueError: pass
        else: raise AssertionError('Accepted an invalid sample')
    unchanged(model,ref)
    with tempfile.TemporaryDirectory(prefix='silin35-check-') as scratch:
        p=Path(scratch)/'state.npz'
        model.save(p)
        loaded=type(model).load(p)
        unchanged(loaded,model)
        size=p.stat().st_size
        # Loading the state must restore future learning as well as readout.
        for q,r in h[48:]:
            args=(code[q].view(1,1,-1),code[220+r].view(1,1,-1))
            loaded.observe(*args)
            model.observe(*args)
        unchanged(model,loaded)
        assert t.equal(model.ask(query,catalog).scores,loaded.ask(query,catalog).scores)
        with np.load(p) as f: raw=dict(f)
        for key in ['m','weights','decoder']+(['P'] if 'P' in raw else []):
            damaged=raw[key].copy()
            damaged.flat[0]=np.nan
            np.savez(p,**{**raw,key:damaged})
            try: type(model).load(p)
            except ValueError: pass
            else: raise AssertionError('Nonfinite state')
    return dict(snapshot_after48=size,turn=model.turn,
                bytes=sum(getattr(model,k).numel()*getattr(model,k).element_size()
                          for k in ('m','weights','decoder','P') if hasattr(model,k)),
                probes=int(query.size(1)),archive=len(catalog))

def audit():
    bank=Bank()
    report={}
    for seed in SEEDS:
        codes=bank.project(seed,1024,True)
        projection=InputProjection(seed)
        single=t.stack([projection(x) for x in bank.raw])
        conflicts=int((single!=codes).sum())
        report[str(seed)]={'projection_single_batch_mismatches':conflicts}
        for tag,net in [('old_live',Network(Circuit(Spec(wide=True),seed))),
                        ('dual',build('dual',seed)),('rls_linear',make('rls_linear',seed)),
                        ('fine_half',make('fine_half',seed))]:
            report[str(seed)][tag]=check(net,codes)
        # One at a time vs scoring the first two histories as a batch.
        for tag in ('delta_dual','rls_linear'):
            net=make(tag,seed,2)
            l=make(tag,seed)
            r=make(tag,seed)
            hh=histories(seed)[0][:2]
            for i in range(60):
                q,y=hh[:,i,:].T
                x=codes[q,None]
                dest=codes[220+y,None]
                net.observe(x,dest)
                l.observe(x[:1],dest[:1])
                r.observe(x[1:],dest[1:])
            for k in ('m','weights','decoder','P'):
                if not hasattr(net,k): continue
                alone=t.cat([getattr(l,k),getattr(r,k)])
                assert t.allclose(alone,getattr(net,k),atol=3e-6,rtol=0)
    save(OUT/'behavior.json',report)
    print('Checked five projections, 20 restores, causal reads and 10 paired histories.')
    print('Per-projection discrepancy count',*[row['projection_single_batch_mismatches'] for row in report.values()])

def times(fn,steps):
    for i in range(15): fn(i)
    values=[]
    for i in range(steps):
        t0=time.perf_counter_ns()
        fn(i)
        values.append((time.perf_counter_ns()-t0)/1000.)
    return dict(p50=float(np.median(values)),p95=float(np.percentile(values,95)),n=steps)

def benchmark(dest,with_encoder):
    seed=19
    data=texts()
    sensory=InputProjection(seed)
    obj={}
    for tag in ('delta_dual','rls_linear','fine_half'):
        net,bank,code=person(tag,seed)
        catalog,_=memory(net,code)
        new=net.clone()
        meta=dict(predict=times(lambda i:net.predict(code[120+i%60][None,None]),300),
            ask60=times(lambda i:net.ask(code[120+i%60][None,None],catalog),300),
            update=times(lambda i:new.observe(code[i%60][None,None],code[220+i%60][None,None]),200))
        obj[tag]=meta
    obj['input_projection']=times(lambda i:sensory(bank.raw[120+i%60]),300)
    if with_encoder:
        e=encoder()
        net,bank,code=person('delta_dual',seed)
        catalog,_=memory(net,code)
        def run(i): return net.ask(sensory(e(data[120+i%60]))[None,None],catalog)
        obj['text_to_decision']=times(run,180)
    obj['units']='us, single arm64 CPU thread, warmed Python, no disk I/O or LLM'
    save(dest,obj)
    print(json.dumps(obj,indent=2))

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser()
    p.add_argument('--timing',type=Path)
    p.add_argument('--with-encoder',action='store_true')
    a=p.parse_args()
    if a.timing is not None: benchmark(a.timing,a.with_encoder)
    else: audit()
