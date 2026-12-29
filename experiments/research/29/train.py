"""Train every planned variant. Output stays in the 29 folder."""
from model import HERE, Trial, RUNS, data, t
from network import fit, B, SEEDS, EPOCHS, LR, AUX, digest, OUT
import time
import json

DEST = HERE/'results'
MODELS = DEST/'models'


def train():
    MODELS.mkdir(parents=True,exist_ok=True)
    report = dict(seeds=SEEDS,epochs=EPOCHS,lr=LR,aux=AUX,torch=t.__version__,
                  source={f.name:digest(f) for f in [HERE/'model.py', HERE/'PLAN.md',
                  OUT/'encoded.npz',*(OUT.parent/f for f in ('lab.py','network.py','score.py','corpus.py','probes.py'))]},
                  trials={})
    for grid,mode in RUNS:
        key = grid+'_'+mode
        d = data(grid)
        model = Trial(grid,mode)
        start = time.perf_counter()
        hist = fit(d,key,model)
        if not all(p.dtype==t.float32 and t.isfinite(p).all() for p in model.parameters()):
            raise ArithmeticError('Non-finite or incorrect dtype in '+key)
        secs = time.perf_counter()-start
        t.save(model.state_dict(), MODELS/(key+'.pt'))
        params = {k:p.numel()//B for k,p in model.named_parameters()}
        report['trials'][key] = dict(params=params,seconds=secs,first=hist[0],last=hist[-1])
        print(key, sum(params.values()), round(secs,2),flush=True)
    (DEST/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    train()
