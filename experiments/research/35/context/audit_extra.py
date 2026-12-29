"""NumPy-only recency and lower-rate checks."""
from audit import ROOT, labels, measure, np, csv, sys


def extra(folder):
    gold,last,probes=labels(folder)
    for tag in ('dual','half','all_ctx'):
        with np.load(folder/('isolate_'+tag+'.npz')) as z, np.load(folder/(tag+'.npz')) as original:
            assert list(z['probes'])==probes
            for train in ('direct','gap'):
                cosine=z[train+'_cos'].astype(float)
                error=z[train+'_error']
                assert cosine.shape==(5,20) and error.shape==(5,2,20) and error.max()<2e-5
                for eta,scores in zip(z['eta'],(original[train][:,0],z[train+'_lower'])):
                    for j,case in enumerate(probes[:6]):
                        metric=measure(scores[:,j],gold,last,None)
                        top=np.sort(scores[:,j],axis=-1)[...,-2:]
                        passed=(top[...,1]>=.32)&(top[...,1]-top[...,0]>=.08)
                        committed=((scores[:,j].argmax(-1)==gold)&passed).all((2,3)).mean()
                        yield dict(network=tag,train=train,test=case,eta=eta,
                            mean_cos=round(cosine.mean(),6), crossing=round(2/(1+np.sqrt(1+4*eta)),6),
                            later_larger=(cosine+eta*cosine**2>1).mean(), max_error=error.max(),committed_four=committed,
                            **{name:metric[name] for name in ('single','quartet','eight','last_answer','gain')})


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    rows=list(extra(ROOT/'evidence'))
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
