"""Isolated cold refit; large raw traces go in a temporary directory only."""
# Keep the process supervising PyTorch jobs free of OpenMP runtime state.
import json, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
SPECS=tuple(json.loads((OUT/'inputs.json').read_text())['models'])
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
from concurrent.futures import ThreadPoolExecutor
import hashlib,subprocess,sys,tempfile,time,argparse

FIRST=(*SPECS,'old32','old64')
def record(path):
    # Hash the uncompressed values with their shape and dtype, not ZIP metadata.
    with np.load(path,allow_pickle=False) as f:
        rec={}
        for k in f:
            a=f[k]
            h=hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B'))
            rec[k]=[list(a.shape),a.dtype.str,h.hexdigest()]
        return rec

def call(folder,*args):
    res=subprocess.run([sys.executable,'-B',*map(str,args)],cwd=folder,text=True,
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if res.returncode:
        raise RuntimeError(f'Failed: {args!r}\n{res.stdout[-3500:]}')
    return res.stdout

def base(tmp):
    call(ROOT,'run35.py','--out',tmp,*SPECS)
def old(tmp,side):
    call(ROOT,'legacy35.py',side,'--out',tmp)
def same(a,b):
    if a.suffix=='.npz':
        assert record(a)==record(b),(a,b)
    else:
        assert digest(a)==digest(b),(a,b)

def core():
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='silin35-raw-') as folder:
        tmp=Path(folder)
        jobs={'legacy64':(old,tmp,64),'networks':(base,tmp),'legacy32':(old,tmp,32)}
        from concurrent.futures import as_completed
        with ThreadPoolExecutor(max_workers=3) as ex:
            fs={ex.submit(fn,*args):k for k,(fn,*args) in jobs.items()}
            for f in as_completed(fs):
                f.result()
                print(fs[f],round(time.monotonic()-start,1),'s',flush=True)
        known=json.loads((OUT/'raw-arrays.json').read_text())
        assert tuple(known)==FIRST
        for tag in FIRST:
            check=record(tmp/(tag+'.npz'))
            assert check==known[tag],tag
        print('raw arrays matched',sum(map(len,known.values())),flush=True)
        same(tmp/'inputs.json',OUT/'inputs.json')
        call(ROOT,'metrics35.py','--out',tmp)
        call(ROOT,'diagnose35.py','--out',tmp,'main','wide')
        for p in ['metrics.json','main_path.json','wide_path.json']:
            same(tmp/p,OUT/p)
        for t in (*FIRST,'nn81','nn512','main_path','wide_path'):
            same(tmp/'evidence'/(t+'.npz'),OUT/'evidence'/(t+'.npz'))
        print('All first-generation outputs reproduced',round(time.monotonic()-start,1),'s',flush=True)

def ports():
    with tempfile.TemporaryDirectory(prefix='silin35-ports-') as folder:
        tmp=Path(folder)
        call(ROOT,'ports35.py','--out',tmp/'ports')
        call(ROOT,'transfer35.py','run','--dev',tmp/'ports','--out',tmp/'held')
        compare(tmp,('ports','held'))

def compare(tmp,subs):
    count=0
    for sub in subs:
        for p in sorted((OUT/sub).iterdir()):
            if p.suffix not in ('.npz','.json'): continue
            same(tmp/sub/p.name,p)
            count+=1
    print('Refit identical',subs,count,'files',flush=True)

def late():
    with tempfile.TemporaryDirectory(prefix='silin35-extras-') as folder:
        tmp=Path(folder)
        call(ROOT,'mixed35.py','--out',tmp/'mixed')
        call(ROOT,'inclination35.py','run','--out',tmp/'inclination')
        call(ROOT,'deviation35.py','run','--out',tmp/'displacement')
        compare(tmp,('mixed','inclination','displacement'))

def more():
    with tempfile.TemporaryDirectory(prefix='silin35-stream-') as folder:
        tmp=Path(folder)
        jobs={'reference':'reference35','joint':'joint35','rank':'rank35',
              'sleep':'sleeptest35','stream':'stream35','matched':'matched35'}
        def rebuild(k):
            call(ROOT,jobs[k]+'.py','--out',tmp/k)
            compare(tmp,(k,))
        with ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(rebuild,jobs))

def focus():
    with tempfile.TemporaryDirectory(prefix='silin35-focus-') as folder:
        tmp=Path(folder)
        for sub,name in (('state','state35'),('binding','binding35'),('temporal','timecheck35'),
                         ('two','two35'), ('separate','separate35'),
                         ('forecast','forecast35'), ('confidence','confidence35'),
                         ('revisit','revisit35'), ('cue','cue35')):
            call(ROOT,name+'.py','--out',tmp/sub)
            compare(tmp,(sub,))
        for stage in ('predict','score'):
            call(ROOT,'role35.py',stage,'--out',tmp/'role')
        call(ROOT,'readout35.py','--out',tmp/'role')
        compare(tmp,('role',))

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser()
    p.add_argument('parts',nargs='+',choices=('core','ports','late','more','focus','manifest'))
    for part in p.parse_args().parts:
        if part=='manifest':
            assert len(p.parse_args().parts)==1
            from run35 import locked,save
            assert locked()==json.loads((OUT/'inputs.json').read_text())['files']
            save(OUT/'raw-arrays.json',{k:record(OUT/(k+'.npz')) for k in FIRST})
        else: globals()[part]()
