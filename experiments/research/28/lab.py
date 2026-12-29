"""No provider calls. Cache only the public encoder's output on this synthetic fixture."""
import os
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import hashlib, json, time, sys, platform
from pathlib import Path
import numpy as np
import torch as t
import torch.nn.functional as F
t.set_num_threads(1)
t.set_num_interop_threads(1)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
BGE=Path(os.environ.get('SILIN_BGE',ROOT.parent/'20'/'.lab'/'bge'))
CHECKS={'model.onnx':'15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc',
         'tokenizer.json':'48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26'}
SEEDS=(19,71,233,509,997)
TH=0.42
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def unit(x):
    return F.normalize(x,dim=-1)
def tri(x):
    return (x>TH).float()-(x< -TH).float()
def quant(x):
    # The forward pass uses exactly the same three symbols as inference.
    # Backpropagate an approximation only inside the clipping interval.
    proxy=x.clamp(-1.4,1.4)
    return tri(x).detach()+(proxy-proxy.detach())

class Encoder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        for k,v in CHECKS.items():
            if digest(BGE/k)!=v: raise ValueError('Unexpected BGE asset: '+k)
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        for k in ['intra','inter']:
            opt.add_session_config_entry(f'session.{k}_op.allow_spinning','0')
        self.model=ort.InferenceSession(str(BGE/'model.onnx'),opt,providers=['CPUExecutionProvider'])
        self.tok=Tokenizer.from_file(str(BGE/'tokenizer.json'))
    def __call__(self,text):
        ids=self.tok.encode(text).ids
        assert len(ids)<=192
        x=np.array([ids],dtype=np.int64)
        z=self.model.run(['last_hidden_state'],dict(input_ids=x,attention_mask=np.ones_like(x),
                                                    token_type_ids=np.zeros_like(x)))[0][0,0]
        assert z.shape==(512,)
        return t.from_numpy(z/np.linalg.norm(z))

class Data:
    def __init__(self,prepare=False):
        from corpus import build
        self.d=build()
        assert all(len(v)==100 for v in self.d.values())
        self.rows=[self.d[m] for m in 'AB']
        for j in range(80,100):
            assert self.rows[0][j]['user']==self.rows[1][j]['user']
            assert self.rows[0][j]['kind']==self.rows[1][j]['kind'] in ('ask','none')
        texts=[[[r['user'],r['reply']] for r in rows] for rows in self.rows]
        self.text_hash=hashlib.sha256(json.dumps(texts,ensure_ascii=False).encode()).hexdigest()
        if prepare:
            enc=Encoder()
            cache={s:enc(s) for s in sorted(set(np.array(texts).flatten()))}
            emb=np.stack([cache[s].numpy() for s in np.array(texts).flatten()]).reshape(2,100,2,512)
            np.savez_compressed(OUT/'encoded.npz',emb=emb,token=self.text_hash)
        with np.load(OUT/'encoded.npz') as file:
            assert file['token'].item()==self.text_hash
            self.raw=t.from_numpy(file['emb'].copy())
        # One common, frozen bottleneck. Neither validation nor test fits a coordinate.
        train=self.raw[:,:60].reshape(-1,512)
        self.mu=train.mean(0)
        _,_,vt=t.linalg.svd(train-self.mu,full_matrices=False)
        basis=vt[:36].T
        signs=basis[basis.abs().argmax(0),t.arange(36)].sign()
        self.proj=(basis*signs).contiguous()
        self.z=self.project(self.raw)
        self.code=tri(self.z)
        self.bank=sorted([(s,i) for s,rows in enumerate(self.rows) for i,r in enumerate(rows)
            if r['kind']=='fact' and i<80], key=lambda p:hashlib.sha256(
                self.rows[p[0]][p[1]]['user'].encode()).digest())
        self.owner=t.tensor([s for s,i in self.bank])
        self.date=t.tensor([i for s,i in self.bank])
        self.known=self.date[None,:]<t.arange(100)[:,None]
        self.gold=t.zeros(2,100,len(self.bank),dtype=t.bool)
        for s,rows in enumerate(self.rows):
            for i,r in enumerate(rows):
                assert bool(r['gold'])==(r['kind']=='ask')
                for y in r['gold']:
                    assert y-1<i
                    self.gold[s,i,self.bank.index((s,y-1))]=True
        self.lookup={k:getattr(self,k)[self.owner,self.date,0] for k in ['raw','z','code']}
        self.keys=self.lookup['code']
        assert self.keys.unique(dim=0).shape==self.keys.shape
        assert (self.code.abs().sum(-1)>0).all()
        self.spans={name:[i for i in range(l,r) if self.rows[0][i]['kind'] in ('ask','none')]
            for name,l,r in [('train',0,60),('dev',60,80),('test',80,100)]}
        assert all(a['kind']==b['kind'] for a,b in zip(*self.rows))
        assert all(self.rows[0][i]['user']==self.rows[1][i]['user'] for i in self.spans['test'])
    def project(self,x):
        return unit((x-self.mu)@self.proj)*6
    def bank_text(self,j):
        s,i=self.bank[int(j)]
        return f'{"AB"[s]}{i+1:02d} · '+self.rows[s][i]['user']

def prepare():
    d=Data(True)
    import tokenizers, onnxruntime
    save('environment.json',dict(cpu=platform.machine(),os=platform.system(),python=sys.version.split()[0],
         torch=t.__version__,ort=onnxruntime.__version__,tokenizers=tokenizers.__version__,numpy=np.__version__,
         weights=CHECKS,checksums=dict(embeddings=hashlib.sha256(d.raw.numpy().tobytes()).hexdigest(),texts=d.text_hash),
         candidates=len(d.bank),training_pairs=int(d.gold[0,:60].any(-1).sum()),
         splits={k:[x+1 for x in v] for k,v in d.spans.items()}))
    print((OUT/'environment.json').read_text())

if __name__=='__main__': prepare()
