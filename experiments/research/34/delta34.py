"""Post-hoc diagnostic. Remove a fixed per-person fingerprint by differencing
two probes with identical prior statements. A difference can still reflect a
threshold interaction and is not, by itself, evidence of understanding."""
import argparse
from run34 import np, Path, write, json, OUT, CASES, unpack
from measure34 import shape, analyze, read
from sketch34 import make_signals, predict


def change(x):
    # P, seed, O, 64 paired topics/orders, cell. Repeating each twice keeps
    # the inherited integer scale 128 for prototype scores without adding data.
    y=x[...,::2,:]-x[...,1::2,:]
    return np.repeat(y,2,axis=-2)


def evaluate(snap):
    out={}
    z=[change(x) for x in snap]
    for f in ['order','pair']:
        v=analyze(*z,f)
        out[f]={k:v[k] for k in ('matched','cross','pooled')}
    return out


def main(out):
    cases={}
    for tag in [*CASES,'off64_42']:
        with np.load(out/(tag+'.npz')) as z:
            snap=[shape(unpack(z[k],int(z['n']))) for k in ('ref','live','new')]
        cases[tag]=evaluate(snap)
    bank=make_signals()
    for m in ['both','stamp']:
        s=predict(bank,m)
        for d in (127,1024,4096):
            cases[m+str(d)]=evaluate([x[...,:d] for x in s])
    for tag,v in cases.items():
        print(tag,*[round(100*v[f][k]['rate'],2)
                        for f in ['order','pair'] for k in ['matched','cross','pooled']])
    for filename,row in [('delta.json',cases),('off64.json',read(out/'off64_42.npz'))]:
        p=out/filename
        if p.exists():
            assert json.loads(p.read_text())==row
        else:
            write(p,row)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args().out)
