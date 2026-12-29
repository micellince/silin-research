"""Fit only the two modules downstream of A. No selection on evaluation data."""
from relay32 import Head, MODES, ROOT, t
from samples32 import OUT, R, STARTS, backbone, Data, train_samples, digest, save, avg, SHA
import argparse

STEPS=40
LR=.008


def names():
    files=[ROOT/p for p in ('PLAN.md','relay32.py','samples32.py','fit32.py','evaluate32.py','holdout.json')]
    files += [R/'28'/p for p in ('lab.py','corpus.py','score.py','network.py','probes.py','results/encoded.npz')]
    files += [R/'30'/p for p in ('model.py','material.py','train.py','school.npz','results/projection.pt')]
    files += [R/'31'/p for p in ('growth.py','experiment.py','new31.json','fresh.npz','results/new_scores.npz','results/lock.json')]
    files += [R/'31/results'/f'{base}_decoder.pt' for base in STARTS]
    return files


def manifest():
    files=names()+[OUT/f'{b}_{v}.pt' for b in STARTS for v in MODES]+[OUT/'fit.json']
    return {str(path.relative_to(R)):digest(path) for path in files}


def losses(net,samples):
    values=[]
    for a,k,y,mask in samples:
        scores=net(a,k)['scores']
        if mask is not None:
            scores=scores.masked_fill(~mask,-1e5)
        loss=-scores.log_softmax(-1).gather(-1,y[...,None]).squeeze(-1).mean(-1)
        values.append((loss,avg(scores.argmax(-1)==y)))
    return (values[0][0]+values[1][0]).sum()*.5,dict(
        loss=[avg(v[0]) for v in values],accuracy=[v[1] for v in values])


def fit(mode,samples):
    net=Head(mode)
    opt=t.optim.Adam(net.parameters(),lr=LR)
    log={}
    initial={k:p.detach().clone() for k,p in net.named_parameters()}
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss,row=losses(net,samples)
        if i in (0,9,19):
            log[i]=row
        loss.backward()
        for p in net.parameters():
            assert t.isfinite(p.grad).all()
            p.grad.clamp_(-.35,.35)
        opt.step()
    with t.no_grad():
        log[STEPS]=losses(net,samples)[1]
        deltas={k:float((v-initial[k]).abs().max()) for k,v in net.named_parameters()}
        assert all(v>0 for v in deltas.values())
        if mode=='random':
            assert t.equal(net.relay.w,Head('random').relay.w)
    return net,dict(steps=log,changed=deltas,
                    parameters=sum(p[0].numel() for p in net.parameters()))


def run(out):
    out.mkdir(exist_ok=True)
    d=Data()
    report={}
    for base in STARTS:
        core,h=backbone(base)
        snapshots={k:v.clone() for k,v in core.state_dict().items()}
        batch=train_samples(core,h,d)
        report[base]={}
        for mode in MODES:
            head,info=fit(mode,batch)
            report[base][mode]=info
            print(base,mode,info['parameters'],info['steps'][STEPS],flush=True)
            t.save(head.state_dict(),out/f'{base}_{mode}.pt')
        assert all(t.equal(snapshots[k],v) for k,v in core.state_dict().items())
    save(out/'fit.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lock',action='store_true')
    args=p.parse_args()
    if (OUT/'lock.json').exists():
        raise SystemExit('Locked run. Use verify32.py --refit for an isolated replay.')
    if args.lock:
        assert digest(ROOT/'holdout.json')==SHA
        save(OUT/'lock.json',manifest())
    else:
        run(OUT)
