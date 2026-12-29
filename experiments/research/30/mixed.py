"""Additional development experiment. See PLAN for the reason for this supplement."""
from model import *
from material import Data, save, pre_material
from train import parameters, rollout, curriculum, doubled, EPOCHS, LAMBDA
from score import metrics, mean_rows

EXTRA = ('mixed','mixed_no_jepa','mixed_wrong')
STEPS = 8


def school_step(net,items,ack,mode):
    # Match across topics as well as between two revisions of the same topic.
    # Present each fact after one irrelevant turn. Its own text is the clean
    # rehearsal cue. Repeated corrections should not erase the current topic.
    a,b,q,r=items.unbind(1)
    given=t.cat((a,b))
    x=given.expand(len(net.seeds),-1,-1)
    h=net.observe(net.blank(len(given)),x.roll(7,1),ack.expand_as(x))
    z,p,c=net.query(h,x)
    scores=distances(c,given)
    match=-(scores*10).log_softmax(2).diagonal(dim1=1,dim2=2).mean(1)
    pre,aux,_=curriculum(net,items,ack,mode)
    return .35*pre+match+.4*aux


def personal(net,d,mode):
    x,y=doubled(d.code[:,:60]).unbind(2)
    mask=d.date<60
    keys=d.keys[mask]
    gold=doubled(d.gold[:,:60,mask])
    allowed=d.known[:60,mask]
    opt=t.optim.Adam([dict(params=net.memory.parameters(),lr=.017),
                      dict(params=net.predictor.parameters(),lr=.006),
                      dict(params=net.online.parameters(),lr=.004)])
    for epoch in range(EPOCHS):
        hist,pred,code=rollout(net,x,y)
        logits=(distances(code,keys)*10).masked_fill(~allowed,-1e4)
        loss=-(logits.log_softmax(2)*gold).sum((1,2))/gold.sum((1,2))
        if mode!='no_jepa':
            observed=y.roll(7,1) if mode=='wrong' else y
            teacher=net.target(hist,x,observed)
            # For each query keep h AND x unchanged. Only replace the reply.
            foils=[net.target(hist,x,observed.roll(i,1)) for i in (3,11,23,37)]
            target=t.stack([teacher,*foils],2)
            sims=(unit(pred).unsqueeze(2)*unit(target)).sum(-1)
            contrast=-(8*sims).log_softmax(2)[:,:,0].mean(1)
            loss=loss+LAMBDA*(objective(pred,teacher)+.35*contrast)
        gradient_step(net,opt,loss)
    return net


def run(d,name,steps,store=False):
    mode={'mixed':'full','mixed_wrong':'wrong','mixed_no_jepa':'no_jepa'}[name]
    base=Silin()
    items,ack=pre_material(d)
    opt=t.optim.Adam(parameters(base),lr=.006)
    for _ in range(steps):
        gradient_step(base,opt,school_step(base,items,ack,mode))
    if store and name=='mixed':
        base.store(OUT/'mixed_birth.pt')
    net=base.subset([i for i in range(len(SEEDS)) for _ in range(2)])
    personal(net,d,mode)
    with t.no_grad():
        _,p,c=rollout(net,*doubled(d.code[:,:80]).unbind(2))
        ix=d.spans['dev']
        _,rows,_=metrics(d,ix,distances(c[:,ix],d.keys))
        valid=mean_rows(rows)
    if store:
        net.store(OUT/(name+'.pt'))
    print(name,steps,'dev r1',round(valid['r1'],3),'dev pair',round(valid['pair'],3),flush=True)
    return valid


if __name__=='__main__':
    d=Data()
    if '--dev' in sys.argv:
        save('mixed_development.json',{n:run(d,'mixed',n) for n in (8,16,32)})
    else:
        save('mixed_fit.json',{name:run(d,name,STEPS,True) for name in EXTRA})
