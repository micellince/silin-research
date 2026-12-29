"""Exploratory question: are neighboring units more alike even across 2x2 input tiles?
Correlate their activity profiles over 20 probes (including no-answer).
Reported by pair. Only variable units are included. No anatomy claim follows.
"""
from score import *
@t.inference_mode()
def measure(d,n):
    h,_=replay(n,d)
    x=t.stack([z[1] for z in branches(n,d,h,d.spans['test'])],1)
    centered=x-x.mean(1,keepdim=True)
    good=(centered.abs().sum(1)>1.e-6)
    corr=unit(centered.mT)@unit(centered.mT).mT
    pair=(good[:,:,None]&good[:,None,:])
    pos=t.arange(144)
    dist=(pos//12)[:,None].sub(pos//12).abs()+(pos%12)[:,None].sub(pos%12).abs()
    different=n.up[:,None]!=n.up[None,:]
    def mean(mask):
        accept=pair&mask
        return ((corr*accept).sum((1,2))/accept.sum((1,2))).mean().item()
    return dict(within=mean((dist==1)&~different),across=mean((dist==1)&different),distant=mean(dist>=6),
                active=float(good.float().mean()))
if __name__=='__main__':
    d=Data()
    result={k:measure(d,n) for k,n in [('untrained',Net(SPEC['F'])),('trained',restore('F')),
             ('permuted',restore('Fperm')),('center',restore('Fcenter')),('shared',restore('Fshare'))]}
    save('spatial.json',result)
    print(result)
