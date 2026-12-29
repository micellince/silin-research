"""Materials and codebook for Silin 34. No labels enter the network."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
R = HERE.parent
sys.path.insert(0, str(R/'33'))
import box33 as b
from box33 import t, np, json, digest, write, SEEDS
from run33 import paths as original_paths


def strings():
    rows = json.loads((HERE/'material.json').read_text())
    assert np.shape(rows)==(10,6,2)
    texts = [v for block in rows for xy in block for v in xy]
    assert len(set(texts))==120
    for p in [R/'31/fresh.npz', R/'32/unseen.npz']:
        with np.load(p) as z:
            assert not set(texts).intersection(z['texts'].tolist())
    return texts


def encode():
    # Only used once to generate the cached features, on the local encoder.
    from lab import Encoder, CHECKS
    text = strings()
    enc = Encoder()
    raw = np.stack([enc(s) for s in text])
    assert raw.shape==(120,512)
    dest=HERE/'cache.npz'
    if dest.exists():
        with np.load(dest) as z:
            assert z['texts'].tolist()==text and np.array_equal(z['raw'],raw)
    else:
        np.savez_compressed(dest,raw=raw,texts=text,encoder_hashes=json.dumps(CHECKS))


def designs():
    # Array axes: pairing condition, order condition, repeat, turn, (question, reply).
    # XOR is used only to assign the experimental conditions, not by the predictor.
    ids=np.tile(np.arange(120).reshape(60,2),(2,2,len(SEEDS),1,1))
    for i,seed in enumerate(SEEDS):
        rng=np.random.default_rng(34000+seed)
        switches=rng.permutation(np.repeat(np.arange(4),5))
        for j,flag in enumerate(switches):
            k=6*(j//2)+1+2*(j%2)
            for p in (0,1):
                for o in (0,1):
                    q_swap=(int(flag)//2)^o
                    r_swap=q_swap^(int(flag)%2)^p
                    y=ids[p,o,i]
                    for col,rev in enumerate((q_swap,r_swap)):
                        if rev:
                            y[[k,k+1],col]=y[[k+1,k],col]
    for part in ids.reshape(-1,10,6,2):
        assert np.array_equal(np.sort(part,axis=1),np.arange(120).reshape(10,6,2))
        assert np.array_equal(part[:,[0,5]],np.arange(120).reshape(10,6,2)[:,[0,5]])
    # Sort each history by question ID to check exactly which answers moved.
    flat=ids.reshape(-1,60,2)
    sorted_ids=np.stack([x[x[:,0].argsort()] for x in flat]).reshape(ids.shape)
    assert np.array_equal(sorted_ids[:,0],sorted_ids[:,1])
    assert np.array_equal(ids[0,...,0],ids[1,...,0])
    assert np.all((sorted_ids[0,...,1]!=sorted_ids[1,...,1]).sum(-1)==40)
    assert np.all((ids[:,0,...,0]!=ids[:,1,...,0]).sum(-1)==40)
    assert np.array_equal(ids[0,0,...,1],ids[1,1,...,1])
    assert np.array_equal(ids[1,0,...,1],ids[0,1,...,1])
    return ids


def material():
    with np.load(HERE/'cache.npz') as z:
        assert z['texts'].tolist()==strings()
        raw=t.from_numpy(z['raw'])
    axes=t.load(R/'30/results/projection.pt',map_location='cpu',weights_only=True)
    c=raw-axes['center']
    ext=t.randn(512,45,generator=t.Generator().manual_seed(31009))
    features=t.cat([b.tri(6*b.unit(c@axes['basis'])),b.tri(b.unit(c)@ext)],-1)
    assert len(t.unique(features,dim=0))==120
    return features


def values(n):
    # Use the same unmodified 81-symbol entrance as 33. Original training
    # history is explicitly discarded. These 120 strings replace it.
    _,ref,live,ack,fill=b.data()
    src=material()
    dummy=src.reshape(1,60,2,81).repeat(2,1,1,1)
    x,ref,live,ack,fill=b.inputs(n,[dummy,ref,live,ack,fill])
    assert t.equal(x[::2],x[1::2])
    lut=x[::2].reshape(5,120,-1)
    ids=designs()
    hist=lut[t.arange(5).reshape(1,1,5,1,1),t.from_numpy(ids)]
    # Pair axis of a 33 box carries two orders, training one pairing at a time.
    return hist.transpose(1,2).reshape(2,10,60,2,n*n),ref,live,ack,fill


def paths():
    return original_paths()+[HERE/x for x in ['material.json','cache.npz','PLAN.md',
                                               'code34.py','run34.py']]


def lock():
    return {str(x.relative_to(R)):digest(x) for x in paths()}


if __name__=='__main__':
    encode()
    print('Encoded',material().shape,designs().shape)
