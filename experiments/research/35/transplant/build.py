"""Generate paired interventions on frozen 92-turn checkpoints. CPU only."""
import copy,hashlib,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from joint35 import material,SEEDS,t,np
from continuing35 import Continuing
from sleep35 import fingerprint
from network35 import normalize,tri
from corpus35 import pack


def train(seed,code,stream):
    p=Continuing(seed)
    events=[(code[x],code[r]) for x,r in stream]
    for q,y in events: p.commit(q,y)
    assert p.turn==92 and p.sleep(events)
    return p


def state_id(obj):
    h=hashlib.sha256(fingerprint(obj.person).encode())
    for name,x in obj.readouts.items():
        h.update(name.encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def cross(people,owner,m,w,h,inputs):
    # The original objects stay untouched. These views are never committed.
    view=copy.copy(people[owner])
    view.person=copy.copy(people[owner].person)
    net=view.person.net=copy.copy(view.person.net)
    net.m=people[m].person.net.m
    net.weights=people[w].person.net.weights
    view.readouts=people[h].readouts
    out=view.forecast(inputs)
    # Signs of the two SVD axes are arbitrary. Record selection of the smaller group.
    r=view.readouts
    key=normalize(net.c.bind(inputs[None],tri(net.m,net.c.theta)))[0]
    chosen=((key-r['origin_k'])@r['left']>0).long()
    small=chosen==r['counts'].argmin()
    return np.stack([x.numpy().astype('i1') for x in out[1:]]),small.numpy()


@t.no_grad()
def generate():
    symbols=[]; routes=[]; refs=[]; histories=[]; held=[]; lookup=[]; prev=[]
    with np.load(ROOT/'results/joint/evidence.npz') as f:
        b0=f['B'][:,:,4,:,:,:,40:72]
        base=f['address'][:,:,4]
    with np.load(ROOT/'results/sleep/evidence.npz') as f:
        local=f['margin'][:,:,3,:,:,1]
    for si,seed in enumerate(SEEDS):
        for fold in range(3):
            code,s,q,readout,_,_=material(seed,fold)
            for fact in range(2):
                st=s['interleaved'][[fact,2+fact]]
                assert np.array_equal(st[0,:,0],st[1,:,0])
                assert np.array_equal(np.sort(st[0,:,1]),np.sort(st[1,:,1]))
                assert np.array_equal(st[0,:,1]!=st[1,:,1],st[0,:,0]>=280)
                assert set(st.flatten()).isdisjoint(np.r_[q,readout])
                people=[train(seed,code,x) for x in st]
                ids=list(map(state_id,people))
                order=list(np.ndindex(2,2,2,2))
                a,b=zip(*(cross(people,*bits,code[q]) for bits in order))
                assert list(map(state_id,people))==ids
                a=np.stack(a).reshape(2,2,2,2,2,32,256)
                b=np.stack(b).reshape(2,2,2,2,32)
                # Read the held actions only after all forecasts are produced.
                gold=people[0].person.reply_codes(code[readout])
                assert t.equal(gold,people[1].person.reply_codes(code[readout]))
                for owner in (0,1):
                    signal=a[owner,owner,owner,owner]
                    assert np.array_equal(pack(signal[0]),b0[si,fold,owner,fact])
                    sim=normalize(t.from_numpy(signal).float())@normalize(gold).T
                    v=sim.reshape(2,2,8,2,4,2)
                    margin=(v[...,0]-v[...,1]).mean(-1).numpy()
                    expected=np.stack([x[si,fold,owner,fact] for x in (base,local)])
                    assert np.allclose(margin,expected,rtol=0,atol=1e-6)
                legacy=[tri(p.person.net.m,p.person.net.c.theta)[0,0].numpy() for p in people]
                prev.append(np.stack(legacy).astype('i1'))
                symbols.append(pack(a))
                routes.append(b)
                histories.append(st)
                held.append(q)
                refs.append(gold.numpy().astype('i1'))
                lookup.append([seed,fold,fact])
        print(seed,'checked',flush=True)
    files=['transplant/PLAN.md','transplant/build.py','joint35.py','individual35.py','continuing35.py',
           'sleep35.py','network35.py','route35.py','overlap35.py','corpus35.py','inclination35.py',
           'deviation35.py','frozen.npz','transfer_cues/cache.npz','implicit_cues/cache.npz']
    sums={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in files}
    return dict(trits=np.stack(symbols),small=np.stack(routes),refs=np.stack(refs),
                history=np.stack(histories).astype('i2'),probe=np.stack(held).astype('i2'),
                index=np.array(lookup),previous=np.stack(prev),source=json.dumps(sums,sort_keys=True))


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    evidence=generate()
    path=HERE/'evidence.npz'
    if path.exists():
        with np.load(path) as z:
            assert set(z.files)==set(evidence)
            for k,v in evidence.items(): assert np.array_equal(z[k],v),k
    else:
        with path.open('xb') as f: np.savez_compressed(f,**evidence)
    print('All endpoints agree with B in joint and C in sleep.')
