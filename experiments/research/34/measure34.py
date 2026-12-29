"""Read full snapshots as anonymous examples, without fitting a decoder."""
from run34 import CASES, OUT, unpack, lock, Path, argparse, np, json, write
from code34 import designs


def shape(x):
    return x.reshape(2,5,2,128,-1)


def score(proto,x):
    # Axes [other factor, seed, tested factor, question, cell].
    # All margins multiplied by 128**2 to preserve exact ties. Double precision
    # is exact for the bounded integer sums even with 4,096 cells.
    d=proto[:,:,0]-proto[:,:,1]
    mid2=(proto[:,:,0]+proto[:,:,1])
    m=256*np.einsum('asijd,asd->asij',x,d,dtype=np.float64)
    m-=(d*mid2).sum(-1)[:,:,None,None]
    single=np.sign(m)
    single[:,:,1]*=-1
    # The paired observer sees both responses to the same stimulus.
    paired=np.sign(m[:,:,0]-m[:,:,1])
    rates=.5+.5*single.mean(axis=(0,2,3))
    pair_rates=.5+.5*paired.mean(axis=(0,2))
    return dict(rate=float(rates.mean()),seeds=rates.tolist(),tie=float((single==0).mean()),
                paired=float(pair_rates.mean()),paired_seeds=pair_rates.tolist())


def analyze(ref,live,new,axis):
    def orient(x):
        return x if axis=='order' else x.transpose(2,1,0,3,4)
    raw,old,x=map(orient,(ref,live,new))
    proto=raw.sum(-2,dtype=np.float64)
    pooled=proto.mean(0,keepdims=True).repeat(2,axis=0)
    diff=x[:,:,0]!=x[:,:,1]
    a=(old==x).mean()
    b=(old==x[:,:,::-1]).mean()
    return dict(same=score(proto,old),matched=score(proto,x),cross=score(proto[::-1],x),
                pooled=score(pooled,x),cell=float(diff.mean()),
                exact=float((~diff.any(-1)).mean()),overlap_advantage=float(a-b))


def read(path):
    with np.load(path) as z:
        n=int(z['n'])
        assert np.array_equal(z['ids'],designs())
        assert np.isfinite(z['loss']).all()
        ref,live,new=[shape(unpack(z[k],n)) for k in ('ref','live','new')]
        assert ref.shape==live.shape==new.shape==(2,5,2,128,n*n)
        y=new.reshape(2,5,2,2,32,2,n*n)
        out=dict(params=int(z['effective_parameters']),threshold=float(z['tau']),
                 active=float((new!=0).mean()),
                 prompt=float((y[...,0,:]!=y[...,1,:]).mean()),
                 topic=float((y!=np.roll(y,1,axis=4)).mean()),
                 loss_start=float(z['loss'][:,0].mean()),loss_end=float(z['loss'][:,-1].mean()))
    for f in ['order','pair']:
        out[f]=analyze(ref,live,new,f)
    return out


def table(row):
    return ' '.join(f'{v*100:6.2f}' for v in [row['active'],row['topic'],row['prompt']] +
        [v for f in ('order','pair') for v in [row[f]['cell'],row[f]['same']['rate'],
         row[f]['matched']['rate'],row[f]['cross']['rate'],row[f]['pooled']['rate'],
         row[f]['matched']['paired'],row[f]['overlap_advantage']]])


def main(out=OUT,partial=False):
    assert lock()==json.loads((out/'inputs.json').read_text())
    rows={}
    print('case     active  topic   ask | cell within matched cross pooled 2views gap | repeat for pairing')
    for case in CASES:
        p=out/f'{case}.npz'
        if not p.exists() and partial:
            continue
        rows[case]=read(p)
        print(case.ljust(9),table(rows[case]),flush=True)
    if not partial:
        dest=out/'metrics.json'
        if dest.exists():
            assert json.loads(dest.read_text())==rows
        else:
            write(dest,rows)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    main(args.out,args.partial)
