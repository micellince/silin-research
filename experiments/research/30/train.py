"""Train the common beginning, then independent personal models, without test replies."""
from model import Silin, distances, gradient_step, objective, t, SEEDS, ROOT, OUT, unit, N
from material import Data, pre_material, save, fingerprint, examples
from network import doubled
import time

VARIANTS = ('full','no_jepa','wrong','cold')
PRE = 60
EPOCHS = 30
LAMBDA = .8


def parameters(net):
    return [p for p in net.parameters() if p.requires_grad]


def teacher_loss(mode,pred,target):
    if mode=='no_jepa':
        return t.zeros(pred.size(0))
    return objective(pred,target)


def curriculum(net,items,ack,mode):
    # 32 topics x both orders x two questions. Each record appears equally
    # often in both positions. Neither slot nor target ID is an input feature.
    a,b,q,r = items.unbind(1)
    x = t.cat((a,b,a,b))
    y = t.cat((b,a,b,a))
    question = t.cat((q,q,r,r))
    answer = t.cat((b,a,a,b))
    foils = t.cat((a,b,b,a))
    expand=lambda v:v.unsqueeze(0).expand(len(net.seeds),-1,-1)
    h=net.blank(len(x))
    branches=[]
    for inp,reply in ((x,ack.expand_as(x)),(y,ack.expand_as(y)),(question,answer)):
        u,real = expand(inp),expand(reply)
        z,p,code = net.query(h,u)
        if mode!='no_jepa':
            tg = net.target(h,u,real.roll(13,1) if mode=='wrong' else real)
            branches.append(teacher_loss(mode,p,tg))
        h=net.online.observed(z,real)
    delta = (unit(code)*(unit(answer)-unit(foils))).sum(-1)
    mem = t.nn.functional.softplus(-8*delta).mean(1)
    paired = (delta.view(len(net.seeds),2,2,-1)>1e-6).all(2).float().mean(-1)
    return mem, (sum(branches)/3 if branches else t.zeros_like(mem)), paired


def pretrain(net,d,mode):
    opt=t.optim.Adam(parameters(net),lr=.012)
    school,ack=pre_material(d)
    log=[]
    for e in range(PRE):
        mem,aux,pair=curriculum(net,school,ack,mode)
        gradient_step(net,opt,mem+LAMBDA*aux)
        if e in (0,9,29,PRE-1):
            log.append(dict(epoch=e+1,mem=mem.detach().tolist(),aux=aux.detach().tolist(),
                            pair=pair.detach().tolist()))
    return log


def rollout(net,x,y):
    # BPTT in blocks of six complete turns. A carried state contains only
    # observations, never forecasts. Truncation cuts gradients, not history.
    h=net.blank()
    states=[]; predictions=[]; codes=[]
    for i in range(x.size(1)):
        if i%6==0:
            h=h.detach()
        states.append(h.detach())
        z,p,c=net.query(h,x[:,i:i+1])
        predictions.append(p)
        codes.append(c)
        h=net.online.observed(z,y[:,i:i+1])
    return [t.cat(v,1) for v in (states,predictions,codes)]


def personalize(net,d,mode):
    # Restrict labels, inputs AND competing records to personal training
    # time. The two-person synthetic index is the same stress test as 28.
    x,y=doubled(d.code[:,:60]).unbind(2)
    early=(d.date<60)
    keys=d.keys[early]
    eligible=d.known[:60,early]
    gold=doubled(d.gold[:,:60,early])
    assert (gold.sum((1,2))==31).all() and not (gold&~eligible).any()
    opt=t.optim.Adam([dict(params=net.memory.parameters(),lr=.017),
                      dict(params=net.predictor.parameters(),lr=.006),
                      dict(params=net.online.parameters(),lr=.004)])
    log=[]
    for e in range(EPOCHS):
        hist,pred,code=rollout(net,x,y)
        logits=(10*distances(code,keys)).masked_fill(~eligible,-1e4)
        mem=-(logits.log_softmax(-1)*gold).sum((1,2))/gold.sum((1,2))
        tg=net.target(hist,x,y.roll(7,1) if mode=='wrong' else y)
        aux=teacher_loss(mode,pred,tg)
        gradient_step(net,opt,mem+LAMBDA*aux)
        if e in (0,9,19,EPOCHS-1):
            out=gold.gather(2,logits.argmax(2,keepdim=True)).sum((1,2))
            log.append(dict(epoch=e+1,mem=mem.detach().tolist(),aux=aux.detach().tolist(),hits=out.tolist()))
    return log


def train():
    OUT.mkdir(exist_ok=True)
    d=Data()
    save('school.json',examples())
    report={}
    for mode in VARIANTS:
        tic=time.perf_counter()
        base=Silin()
        early=pretrain(base,d,mode) if mode!='cold' else []
        if mode=='full':
            base.store(OUT/'birth.pt')
        net=base.subset([i for i in range(len(SEEDS)) for _ in range(2)])
        assert all(t.equal(p[::2],p[1::2]) for p in net.parameters())
        late=personalize(net,d,mode)
        assert all(p.dtype==t.float32 and t.isfinite(p).all() for p in net.parameters())
        net.store(OUT/(mode+'.pt'))
        report[mode]=dict(pre=early,personal=late,params=sum(p.numel() for p in parameters(net))//10,
                          teacher=sum(p.numel() for p in net.teacher.parameters())//10)
        print(mode,'pre','-' if not early else t.tensor(early[-1]['pair']).mean(0).tolist(),
              'personal',late[-1]['hits'],'seconds',round(time.perf_counter()-tic,1),flush=True)
    save('fit.json',report)

if __name__=='__main__':
    train()
