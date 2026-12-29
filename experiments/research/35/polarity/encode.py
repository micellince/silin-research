"""Optional. Use the same two verified local BGE assets, one text per call."""
from fixture import DIR,BASE,verify
import sys,os,json
sys.path.insert(0,str(BASE.parent/'28'))
from lab import Encoder,CHECKS,np
questions=verify()
os.environ['HF_HUB_OFFLINE']='1'
enc=Encoder()
raw=np.stack([enc(s).numpy() for s in questions])
assert raw.shape==(32,512) and np.isfinite(raw).all()
assert np.allclose(np.linalg.norm(raw,axis=-1),1)
with np.load(BASE/'frozen.npz',allow_pickle=False) as z:
    assert json.loads(z['checks'].item())==CHECKS
    assert not set(z['texts'])&set(questions)
p=DIR/'cache.npz'
if p.exists():
    with np.load(p,allow_pickle=False) as z:
        assert np.array_equal(z['text'],questions) and np.array_equal(z['raw'],raw)
        assert json.loads(z['checks'].item())==CHECKS
else:
    with p.open('xb') as f:
        np.savez_compressed(f,text=questions,raw=raw,checks=json.dumps(CHECKS))
print('Offline embeddings verified:',raw.shape)
