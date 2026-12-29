"""Exploratory tests after opening the original evaluation. Do not use to pick a model.
Keep optimizer, input and output format, examples and seeds from F unchanged.
"""
from score import *
from lock import make

class Mixed(Net):
    def __init__(self,kind):
        super().__init__(SPEC['F'])
        self.kind=kind
        if kind=='fixed':
            self.decode.requires_grad_(False)
        if kind=='tied':
            def mean_pair(g):
                return g.reshape(-1,2,36,36).mean(1).repeat_interleave(2,0)
            self.decode.register_hook(mean_pair)
    def signal(self,x):
        if self.kind=='softInside':return t.tanh(x)
        return super().signal(x)
    def heads(self,f):
        q=t.bmm(f,self.decode)
        code=(t.tanh(q) if self.kind=='softQuery' else (quant(q) if t.is_grad_enabled() else tri(q)))
        return code,unit(t.bmm(f,self.forecast))

def refit(d,kind):
    n=Mixed(kind)
    if kind=='fixed':
        # Same forward as F. The decoder is a constant identity map.
        x=doubled(d.code[:,:60]).flatten(1,2)
        y=doubled(d.z[:,:60]).flatten(1,2)
        gold=doubled(d.gold[:,:60])
        opt=t.optim.Adam([n.w,n.forecast],lr=LR)
        for i in range(EPOCHS):
            opt.zero_grad(set_to_none=True)
            _,codes,pred=n.roll(x)
            scores=unit(codes[:,::2])@unit(d.keys).T
            lp=(scores*10).masked_fill(~d.known[:60],-1e4).log_softmax(-1)
            m=-(lp*gold).sum((1,2))/gold.sum((1,2))
            aux=1-(pred[:,:-1]*unit(y[:,1:])).sum(-1).mean(1)
            (m+AUX*aux).sum().backward()
            for p in [n.w,n.forecast]:p.grad.clamp_(-.4,.4)
            opt.step()
        assert t.equal(n.decode,t.eye(36).repeat(B,1,1))
    else:
        fit(d,kind,n)
    if kind=='tied':assert t.equal(n.decode[::2],n.decode[1::2])
    return n

@t.no_grad()
def assess(d,n):
    h,hist=replay(n,d)
    scores=lookup(collect(hist),d.keys)
    tr=d.spans['train'];dv=d.spans['dev'];ix=d.spans['test']
    cut,_,_=metrics(d,dv,scores[:,dv])
    cuts,trainrow,_=metrics(d,tr,scores[:,tr],cut)
    tests=lookup(collect(branches(n,d,h,ix)),d.keys)
    _,m,_=metrics(d,ix,tests,cut)
    opposite=lookup(collect(branches(swap(n,['w']),d,h,ix)),d.keys)
    return dict(train=mean_rows(trainrow),test=mean_rows(m),swapped_connector=mean_rows(metrics(d,ix,opposite,cut)[1]),seeds=m)

def main():
    make()
    d=Data()
    tests={k:assess(d,refit(d,k)) for k in ['fixed','tied','softInside','softQuery']}
    # Independent check: for the original F, can the decoder alone recover
    # the target with all learned local neighbor weights removed at test?
    net=restore('F')
    net.w.data.zero_()
    tests['cutW']=assess(d,net)
    for k,r in tests.items():
        print(k,'train %.1f  test %.1f  paired %.1f  swapW %.1f'%tuple(100*x for x in
           [r['train']['r1'],r['test']['r1'],r['test']['pair'],r['swapped_connector']['r1']]))
    save('posthoc.json',tests)

if __name__=='__main__':main()
