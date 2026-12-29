"""Stage 1. Commit real synthetic events, emit one snapshot per isolated query.

No test-side pair membership, condition index or answer code enters forecast.
"""
import sys,hashlib,json
from fixture import DIR,BASE,sha,digest
sys.path.insert(0,str(BASE))
from corpus35 import t,np,SEEDS,entrance,pack,save
from joint35 import material
from route35 import Route
from network35 import project
from continuing35 import Continuing
from metrics35 import save_ev

t.set_num_interop_threads(1)
assert t.get_num_threads()==t.get_num_interop_threads()==1

def sources():
    files=['network35.py','route35.py','corpus35.py','overlap35.py','individual35.py',
           'continuing35.py','sleep35.py','joint35.py','deviation35.py','inclination35.py',
           'metrics35.py','probes.tsv','unknown.tsv','frozen.npz','implicit_cues/cache.npz',
           'implicit_cues/cues.json','transfer_cues/cache.npz','transfer_cues/cues.json',
           'transfer_cues/answers.json','../30/results/projection.pt','../34/material.json']
    files+=['polarity/'+n for n in ('lock.json','cache.npz','predict.py','score.py')]
    return {s:digest(BASE/s) for s in files}

def snapshot(net):
    h=hashlib.sha256()
    h.update(str((net.turn,net.prepared)).encode())
    for v in (*net.person._state().values(),*net.readouts.values()):
        h.update(memoryview(v.contiguous().numpy()).cast('B'))
    return h.digest()

@t.no_grad()
def forecast(seed,events,queries):
    net=Continuing(seed)
    assert len(events)==92
    for x,y in events:
        net.commit(x,y)
    active=net.sleep(events)
    assert net.turn==92 and net.active==active
    before=snapshot(net)
    obs=[]
    for q in queries.unbind(0):
        assert q.shape==(1024,)
        out=net.forecast(q)
        obs.append(t.stack((out.contribution[0],out.displacement[0])))
    assert snapshot(net)==before
    return t.stack(obs,1).to(t.int8).numpy(),active

def run():
    # Seal the implementation before any query. No results from any earlier
    # experiment are needed. The label-free cache is in sentence-hash order.
    save(DIR/'inputs.json',sources())
    with np.load(DIR/'cache.npz',allow_pickle=False) as z:
        hashes=[sha(s.encode()) for s in z['text']]
        assert len(set(hashes))==32 and hashes==sorted(hashes)
        assert z['raw'].shape==(32,512) and z['raw'].dtype==np.float32
        wide=entrance(t.from_numpy(z['raw']))[1]
    preds=[]
    active=[]
    for seed in SEEDS:
        queries=project(wide,Route(),seed)
        assert t.unique(queries,dim=0).size(0)==32
        for fold in range(3):
            code,streams,*_=material(seed,fold)
            histories=streams['interleaved']
            assert histories.shape==(4,92,2)
            for h in histories:
                events=[(code[x],code[y]) for x,y in h]
                p,a=forecast(seed,events,queries)
                preds.append(p)
                active.append(a)
        print('Completed',seed,flush=True)
    pred=np.stack(preds).reshape(5,3,2,2,2,32,256)
    data=dict(B=pack(pred[:,:,:,:,0]),C=pack(pred[:,:,:,:,1]),
              active=np.array(active).reshape(5,3,2,2),hashes=np.array(hashes),seeds=np.array(SEEDS))
    save_ev(DIR,'signals',data)
    print('Frozen 60 trajectories, 32 independent questions each.')

if __name__=='__main__':
    run()
