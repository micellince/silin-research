from box33 import *

def paths():
    return [R/x for x in ['28/lab.py','28/probes.py','28/score.py','28/network.py','28/corpus.py',
        '28/results/encoded.npz','30/model.py','30/results/projection.pt','31/new31.json','31/fresh.npz',
        '32/holdout.json','32/unseen.npz','33/PLAN.md','33/box33.py','33/run33.py']]


def lock():
    return {str(x.relative_to(R)):digest(x) for x in paths()}


def timing(net,h,x):
    with t.inference_mode():
        one=deepcopy(net)
        for p in one.parameters():
            p.data=p.data[:1].clone()
        for _ in range(10):
            one.predict(h[:1],x[:1])
        costs=[]
        for _ in range(120):
            start=time.perf_counter_ns()
            one.predict(h[:1],x[:1])
            costs.append((time.perf_counter_ns()-start)/1000.)
    return dict(median_us=float(np.median(costs)),p95_us=float(np.percentile(costs,95)))


def evaluate(n,d,dest):
    start=time.monotonic()
    net=Box(n)
    frozen=deepcopy(net).requires_grad_(False)
    assert all(t.equal(p[::2],p[1::2]) for p in net.parameters())
    history,ref,live,ack,filler=inputs(n,d)
    assert t.equal(live[::2],live[1::2])
    log=fit(net,history)
    net.requires_grad_(False).eval()
    train_seconds=time.monotonic()-start
    h=read_history(net,history)
    h0=read_history(frozen,history)
    obs={}
    for mode,model,state in [('train',net,h),('frozen',frozen,h0),('zero',net,net.blank())]:
        obs[mode+'_ref']=probes(model,state,ref,ack,filler)[0]
        y,z=probes(model,state,live,ack,filler,mode=='train')
        obs[mode+'_live']=y
        if z is not None:
            obs['train_lag8']=z
    # Identical initial weights and identical state MUST give identical outputs.
    ctr=probes(frozen,frozen.blank(),live[:,:8],ack,filler)[0]
    assert np.array_equal(ctr[::2],ctr[1::2])
    check=probes(net,h,live[:,:8],ack,filler)[0]
    assert np.array_equal(check,np.concatenate([obs['train_live'][:,:16],obs['train_live'][:,64:80]],1))
    # Extra negative control: do the paired learned weights react differently to
    # a shared history even at the very first question with no prior state?
    q=live[:,:,2:].reshape(BATCH,64,-1)
    obs['no_context']=t.cat([net.predict(net.blank(),v) for v in q.split(16,1)],1).to(t.int8).numpy()
    obs.update(projected=live.to(t.int8).numpy(),h80=h.to(t.int8).numpy())
    gain=net.online.gain(q)
    fan=(net.online.sense.idx!=0).sum(1)
    changed=0.
    for p,f in zip(net.parameters(),frozen.parameters()):
        changed+=float((p-f).square().sum())/BATCH
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f'n{n}.npz',**obs)
    meta=dict(side=n,trained_steps=30,loss=log,train_s=train_seconds,
              run_s=time.monotonic()-start,fan=float(fan.float().mean()),
              params=127*n*n+2,live_params=int(fan.sum())*5+2*n*n+2,
              gate_saturation=float((gain.abs()>.95).double().mean()),
              mean_gain=gain.mean((0,1)).tolist(),rms_delta_with_teacher=(changed/(127*n*n+2+77*n*n+2))**.5,
              timing=timing(net,h,q[:,:1]),checks=dict(clone=True,replay=True))
    write(dest/f'n{n}.json',meta)
    print(n,round(meta['train_s'],3),round(meta['run_s'],3),meta['timing'],flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--sides',type=int,nargs='+',default=SIZES,choices=SIZES)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--seal',action='store_true')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True)
    seal=args.out/'inputs.json'
    if args.seal:
        with seal.open('x') as f:json.dump(lock(),f,indent=2)
    assert lock()==json.loads(seal.read_text())
    d=data()
    for n in args.sides:
        if (args.out/f'n{n}.npz').exists():raise FileExistsError('Use a fresh output directory.')
        evaluate(n,d,args.out)
