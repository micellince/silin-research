"""Produce only the missing masked histories. Run from null35 with Python -B."""
import hashlib, json, os, sys, time
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from joint35 import material, SEEDS, np, t
from continuing35 import Continuing
from corpus35 import pack, unpack
t.set_num_threads(1)
t.set_num_interop_threads(1)

FILES=('null35/PLAN.md','null35/generate.py','joint35.py','continuing35.py','individual35.py',
       'overlap35.py','route35.py','network35.py','sleep35.py','inclination35.py',
       'deviation35.py','corpus35.py','frozen.npz','transfer_cues/cache.npz',
       'implicit_cues/cache.npz','../30/results/projection.pt','results/joint/evidence.npz',
       'results/sleep/evidence.npz','transplant/evidence.npz')

def digest():
    return {k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in FILES}


def assignments(stream,seed,fold):
    # stream axes: habit, fact, time, question-or-reply
    base=stream[0,0]
    q=base[:,0]
    assert np.all(stream[:,:,:,0]==q)
    idx=np.flatnonzero(q>=280)
    topics=np.unique(q[idx]//2)
    assert len(idx)==32 and len(topics)==16
    rows=np.array([np.flatnonzero(q//2==i) for i in topics])
    assert rows.shape==(16,2)
    form=base[rows,1]//2
    assert np.array_equal(form[:,0],form[:,1])
    pools=np.array([np.flatnonzero(form[:,0]==i) for i in np.unique(form)])
    assert pools.shape==(8,2)
    def swap(mask):
        chosen=rows[mask]
        result=stream.copy()
        result[:,:,chosen,1]=stream[:,:,chosen[:,::-1],1]
        return result
    assert np.array_equal(swap(np.ones(16,bool)),stream[::-1])
    out=[stream]
    for j in range(8):
        coins=np.random.default_rng([353591,seed,fold,j]).integers(0,2,8)
        mask=np.zeros(16,bool)
        mask[pools[np.arange(8),coins]]=True
        out.append(swap(mask))
    return np.stack(out)


def originals():
    with np.load(ROOT/'transplant/evidence.npz') as f:
        assert f['index'].tolist()==[[s,k,u] for s in SEEDS for k,u in np.ndindex(3,2)]
        a=unpack(f['trits'].swapaxes(0,1),256)
        diagonal=np.stack([a[:,h,h,h,h] for h in (0,1)],axis=1)
        b=diagonal.reshape(5,3,2,2,2,32,256).swapaxes(2,3)
        hist=f['history'].reshape(5,3,2,2,92,2).swapaxes(2,3)
        ask=f['probe'].reshape(5,3,2,32)
        ref=f['refs'].reshape(5,3,2,8,256)
    with np.load(ROOT/'results/joint/evidence.npz') as f:
        assert np.array_equal(pack(b[:,:,:,:,0]).transpose(1,2,3,4,0,5,6),f['B'][:,:,4,:,:,:,40:72])
        value_b=f['address'][:,:,4]
    with np.load(ROOT/'results/sleep/evidence.npz') as f:
        value_c=f['margin'][:,:,3,:,:,1]
        active=f['meta'][:,:,3,:,:,0].astype(bool)
    return b,hist,ask,ref,active,np.stack([value_b,value_c],axis=4)


@t.no_grad()
def generate():
    started=time.monotonic()
    source=digest()
    diag,history,q0,ref0,enabled,original=originals()
    histories=np.empty((5,3,9,2,2,92,2),'i2')
    asks=np.empty((5,3,32),'i2')
    held=np.empty((5,3,8),'i2')
    refs=np.empty((5,3,8,256),'i1')
    symbols=np.empty((5,3,9,2,2,2,32,256),'i1')
    active=np.empty((5,3,9,2,2),bool)
    count=0
    for i,seed in enumerate(SEEDS):
        for k in range(3):
            code,streams,q,r,_,_=material(seed,k)
            base=streams['interleaved'].reshape(2,2,92,2)
            assert np.array_equal(history[i,k],base) and np.all(q0[i,k]==q)
            asks[i,k],held[i,k]=q,r
            stories=assignments(base,seed,k)
            histories[i,k]=stories
            symbols[i,k,0],active[i,k,0]=diag[i,k],enabled[i,k]
            seen={}
            for j,h,f in np.ndindex(8,2,2):
                story=stories[j+1,h,f]
                key=story.tobytes()
                if key not in seen:
                    person=Continuing(seed)
                    events=[(code[x],code[y]) for x,y in story]
                    for event in events: person.commit(*event)
                    on=person.sleep(events)
                    forecast=person.forecast(code[q])
                    assert person.turn==92 and person.active==on
                    seen[key]=(np.stack([a.numpy().astype('i1') for a in forecast[1:]]),on)
                    count+=1
                symbols[i,k,j+1,h,f],active[i,k,j+1,h,f]=seen[key]
            # Only this frozen content map sees the held actions, after predictions.
            refs[i,k]=person.person.reply_codes(code[r]).numpy().astype('i1')
            assert np.all(ref0[i,k]==refs[i,k])
        print('seed',seed,'unique new histories',count,'elapsed',round(time.monotonic()-started,1),flush=True)
    assert digest()==source
    return dict(seeds=np.asarray(SEEDS),histories=histories,questions=asks,held=held,
                refs=pack(refs),trits=pack(symbols),active=active,original_scores=original,
                unique_new=np.array(count),source=json.dumps(source,sort_keys=True))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    path=HERE/'evidence.npz'
    if path.exists() and '--compare' not in sys.argv:raise SystemExit('Existing evidence. Use verify.py or rerun with --compare.')
    data=generate()
    if path.exists():
        with np.load(path,allow_pickle=False) as stored:
            assert set(data)==set(stored.files)
            for k,v in data.items():assert np.array_equal(v,stored[k]),k
    else:
        with path.open('xb') as f:np.savez_compressed(f,**data)
