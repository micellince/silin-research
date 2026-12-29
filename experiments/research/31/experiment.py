"""Matched growth from the very same 9x9 tensors, including Adam moments."""
from growth import (HERE, OUT, GrowNet, t, F, SEEDS, load, pad, grow,
                    grow_optimizer, distances, gradient_step, objective, encode, unit, tri)
from lab import Data, digest, np
from network import doubled
from score import metrics,mean_rows
from train import rollout
from functools import lru_cache
from copy import deepcopy
import json
import time

STARTS=('birth','mixed_birth','cold')
GROUPS={'decoder':(9,False),'joint':(15,True),'joint_raw':(15,False),'fixed9':(9,False),'fixed6':(6,False)}
B=len(SEEDS)*2
AXES=t.load(HERE.parent/'30/results/projection.pt',map_location='cpu',weights_only=True)
WIDTH=(6,9,12,15)
EPOCHS=(8,8,8,6)
STOPS=(16,32,48,60)


def save(file,data):
    (OUT/file).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def avg(a):
    return a.double().mean().item()


@lru_cache(None)
def expand_matrix(side):
    return t.randn(81,side**2-(side-3)**2,generator=t.Generator().manual_seed(88100+side))


def input_code(x,side,limited):
    # The paired intervention cannot see any richer text than decoder-only.
    # New sites see different static combinations of the SAME 81 symbols.
    if not limited or side<=9:
        return encode(x,AXES,side)
    core=encode(x,AXES,9)
    return t.cat([core]+[tri(unit(core)@expand_matrix(r)) for r in range(12,side+1,3)],-1)


def start(base):
    common=GrowNet() if base=='cold' else load(HERE.parent/'30/results'/(base+'.pt'))
    net=common.subset([i for i in range(len(SEEDS)) for _ in range(2)]).train()
    opt=t.optim.Adam([dict(params=net.memory.parameters(),lr=.017),
                      dict(params=net.predictor.parameters(),lr=.006),
                      dict(params=net.online.parameters(),lr=.004)])
    return net,opt,net.blank()


def keys(d,read):
    return encode(d.lookup['raw'],AXES,read)


@t.no_grad()
def audit(net,new,h,d,stop,limited):
    # A bounded prefix also tests nonzero new inputs, not just padded states.
    x,y=doubled(input_code(d.raw[:,:stop],new.side,limited)).unbind(2)
    prev=h.expand(-1,stop,-1)
    def images(model,past):
        u,v=x[:,:,:model.n],y[:,:,:model.n]
        return (*model.query(past,u),model.observe(past,u,v),model.target(past,u,v))
    a=images(net,prev)
    b=images(new,pad(prev,new.side))
    diff=[int((old!=fresh[:,:,:old.size(-1)]).sum()) for old,fresh in zip(a,b)]
    assert not b[2][:,:,net.m:].count_nonzero()
    assert sum(diff)==0,(net.side,new.side,diff)
    return dict(input_images=stop*B,prior_grid_changes=diff)


def episode(net,opt,h,d,phase,group):
    lo=0 if phase==0 else STOPS[phase-1]
    hi=STOPS[phase]
    maximum,limited=GROUPS[group]
    width=min(WIDTH[phase],maximum)
    read=width if group.startswith('fixed') else WIDTH[phase]
    check=None
    if (net.side,net.decoder_side)!=(width,read):
        new=grow(net,width,read)
        check=audit(net,new,h,d,lo,limited)
        opt=grow_optimizer(opt,net,new)
        net=new
        h=pad(h,net.side)
    raw=d.raw[:,:hi]
    x,y=doubled(input_code(raw,net.side,limited)).unbind(2)
    early=d.date<hi
    bank=keys(d,net.decoder_side)[early]
    valid=d.known[:hi,early]
    gold=doubled(d.gold[:,:hi,early])
    assert (gold.sum((1,2))>0).all() and not (gold&~valid).any()
    initial_w=net.memory.w.detach().clone()
    initial_body=net.online.sense.w.detach().clone()
    # Replay copies are not live state. Only newly arrived turns below
    # are committed once, after the update for that block.
    for _ in range(EPOCHS[phase]):
        hist,pred,code=rollout(net,x,y)
        logits=(10*distances(code,bank)).masked_fill(~valid,-1e4)
        recall=-(logits.log_softmax(-1)*gold).sum((1,2))/gold.sum((1,2))
        forecast=objective(pred,net.target(hist,x,y))
        gradient_step(net,opt,recall+.8*forecast)
    with t.no_grad():
        assert not t.equal(initial_w,net.memory.w)
        assert not t.equal(initial_body,net.online.sense.w)
        for i in range(lo,hi):
            h=net.observe(h,x[:,i:i+1],y[:,i:i+1])
        _,_,code=rollout(net,x,y)
        choice=distances(code,bank).masked_fill(~valid,-1e4).argmax(2,keepdim=True)
        correct=gold.gather(2,choice).squeeze(2)
        params=sum(p.numel() for p in net.parameters() if p.requires_grad)//B
        record=dict(through=hi,side=net.side,read=net.decoder_side,params=params,check=check,
            trained=avg(correct[gold.any(2)]),body_delta=float((net.online.sense.w-initial_body).abs().max()),
            decoder_delta=float((net.memory.w-initial_w).abs().max()),active=avg(h!=0),
            new_output_activity=avg(code[:,:,81:]!=0) if net.m>81 else None)
    return net,opt,h,record


def clone(net,opt,h):
    # Deepcopy as one object so optimizer references point to the clone.
    nn,oo,hh=deepcopy((net,opt,h))
    params={id(p) for p in nn.parameters() if p.requires_grad}
    assert params=={id(p) for g in oo.param_groups for p in g['params']}
    assert t.equal(h,hh) and h.data_ptr()!=hh.data_ptr()
    for a,b in zip(net.parameters(),nn.parameters()):
        assert t.equal(a,b) and a.data_ptr()!=b.data_ptr()
        for k,v in opt.state.get(a,{}).items():
            assert t.equal(v,oo.state[b][k]) and v.data_ptr()!=oo.state[b][k].data_ptr()
    return nn,oo,hh


def snapshot(net,h,path):
    t.save(dict(seeds=list(net.seeds),side=net.side,decoder_side=net.decoder_side,
                weights=net.state_dict(),h=h.to(t.int8)),OUT/path)


def restore(base,group):
    path=OUT/(base+'_'+group+'.pt')
    return load(path),t.load(path,weights_only=True,map_location='cpu')['h'].float()


def fit_base(base,d):
    report={}
    origin=start(base)
    stage1=episode(*origin,d,0,'decoder')
    stage2=episode(*clone(*stage1[:3]),d,1,'decoder')
    snapshot(stage2[0],stage2[2],base+'_fork.pt')
    for group in GROUPS:
        small=group=='fixed6'
        active=clone(*(stage1 if small else stage2)[:3])
        logs=[stage1[3]]+([] if small else [stage2[3]])
        for phase in range(1 if small else 2,len(STOPS)):
            net,opt,h,record=episode(*active,d,phase,group)
            active=net,opt,h
            logs.append(record)
        report[group]=logs
        snapshot(net,h,base+'_'+group+'.pt')
        print(base,group,net.n,net.m,'fit',round(logs[-1]['trained'],3),flush=True)
    return report


@t.no_grad()
def frozen(d,base,group):
    net,h=restore(base,group)
    limited=GROUPS[group][1]
    seq=doubled(input_code(d.raw,net.side,limited))
    bank=keys(d,net.decoder_side)
    dev=[]
    for i in range(60,80):
        u,v=seq[:,i:i+1].unbind(2)
        z,p,c=net.query(h,u)
        dev.append(c)
        h=net.online.observed(z,v)
    dx=d.spans['dev']
    cut,_,_=metrics(d,dx,distances(t.cat(dev,1)[:,[j-60 for j in dx]],bank))
    ix=d.spans['test']
    x=seq[:,ix,0]
    z,p,c=net.query(h.expand_as(x),x)
    scores=distances(c,bank)
    _,rows,raw=metrics(d,ix,scores,cut)
    _,r0,_=metrics(d,ix,distances(net.query(t.zeros_like(x),x)[2],bank),cut)
    report=dict(memory=mean_rows(rows),reset=mean_rows(r0),per_seed=rows,cut=cut,
                active=avg(p!=0),code_active=avg(c!=0))
    return net,h,report,raw['scores']


def train_all():
    OUT.mkdir(exist_ok=True)
    d=Data()
    logs={};summary={};scores={}
    for base in STARTS:
        logs[base]=fit_base(base,d)
        summary[base]={}
        for group in GROUPS:
            _,_,result,raw=frozen(d,base,group)
            summary[base][group]=result
            scores[base+'_'+group]=raw.numpy()
            print('previous',group,round(result['memory']['r1'],4),flush=True)
    save('fit.json',logs)
    save('previous.json',summary)
    np.savez_compressed(OUT/'scores.npz',**scores)


if __name__=='__main__':
    train_all()
