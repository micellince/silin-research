"""Local synthetic example. An index locates cached input; no index reaches the model."""
import argparse
from corpus35 import ROOT,R,OUT,Path,SEEDS,np,t,tri,json,sys,generator,texts,histories,Bank
from network35 import normalize
from route35 import Dual
from overlap35 import make,Regularized,VARIANTS

class InputProjection:
    """Cache the shared sensory projection once. New text needs the local BGE files."""
    def __init__(self,seed):
        self.center=t.load(R/'30/results/projection.pt',weights_only=True,
                           map_location='cpu')['center']
        self.map=t.randn(4096,512,generator=generator(33000+seed))[:1024].clone()

    def __call__(self,raw):
        if raw.shape[-1]!=512 or raw.dtype!=t.float32 or not t.isfinite(raw).all():
            raise ValueError('A finite float32 encoder vector of length 512 is required')
        return tri(normalize(normalize(raw-self.center))@self.map.T)

def encoder():
    sys.path.insert(0,str(R/'28'))
    from lab import Encoder
    return Encoder()

def person(tag='delta_dual',seed=19,world=0):
    if not (seed in SEEDS and type(world) is int and 0<=world<61):
        raise ValueError('Use a seed and stream from the factorial fixture')
    model=make(tag,seed)
    bank=Bank()
    code=bank.project(seed,1024,True)
    for q,r in histories(seed)[0][world]:
        model.observe(code[q].view(1,1,-1),code[220+r].view(1,1,-1))
    return model,bank,code

def memory(net,code):
    # One reply code per unique observed text. No question ID or chronology.
    perm=np.random.default_rng(35219+net.c.seed).permutation(60)
    return net.c.content(code[220:][perm]),perm

def show(net,query,code):
    archive,perm=memory(net,code)
    out=net.ask(query.reshape(1,1,-1),archive)
    top=out.scores.flatten().topk(3)
    accepted=int(out.choice[0,0])>=0
    return dict(turn=net.turn,active_A=int(out.A.count_nonzero()),active_B=int(out.B.count_nonzero()),
                result='达到实验门槛' if accepted else '未达到实验门槛',
                leading=[(str(texts()[220+perm[i]]),round(float(s),5))
                         for i,s in zip(top.indices,top.values)])

def main(a):
    net,bank,code=person(a.model,a.seed,a.world)
    if a.text is not None:
        if not a.text.strip(): raise ValueError('Empty question')
        entry=InputProjection(a.seed)
        q=entry(encoder()(a.text))
        prompt=a.text
    else:
        q=code[a.probe]
        prompt=texts()[a.probe]
    if a.checkpoint:
        if a.checkpoint.exists(): raise FileExistsError(a.checkpoint)
        net.save(a.checkpoint)
        net=type(net).load(a.checkpoint)
    row=dict(question=str(prompt),world=a.world,seed=a.seed,model=a.model,**show(net,q,code))
    print(json.dumps(row,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=tuple(VARIANTS),default='delta_dual')
    p.add_argument('--seed',type=int,default=19,choices=SEEDS)
    p.add_argument('--world',type=int,default=0)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--probe',type=int,choices=range(220),metavar='0..219',default=121)
    group.add_argument('--text',help='Requires the optional local encoder')
    p.add_argument('--checkpoint',type=Path,help='New path for a learned state, no archive')
    main(p.parse_args())
