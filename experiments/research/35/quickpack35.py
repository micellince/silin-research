"""Create the small text-loop kit using only already-frozen synthetic inputs."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys
import tempfile
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
FILES=('session35','longhistory35','continuing35','individual35','temporal35','network35','route35',
       'overlap35','sleep35','corpus35','demo35','quick35')


def prepare():
    # Kept out of the bundle, so the demo never needs the bulk audit data.
    import json
    from mixed35 import design, OPEN, cues, TARGET
    from joint35 import material
    from metrics35 import save_ev
    seed=71
    _,streams,probe,held,*_=material(seed,0)
    rows,flags,truth,_=design(seed)
    chosen=int(np.flatnonzero(flags[0].repeat(2))[0])
    scenes=json.loads((HERE/'results/walk.json').read_text())['scenes']
    indexed={}
    def extend(items):
        for i in items: indexed.setdefault(int(i),len(indexed))
    with np.load(HERE/'frozen.npz') as a, np.load(HERE/'transfer_cues/cache.npz') as b, \
         np.load(HERE/'implicit_cues/cache.npz') as c, np.load(HERE/'context/cues.npz') as d:
        texts=np.concatenate((a['texts'],b['text'],c['text'],d['texts']))
        raw=np.concatenate((a['raw'],b['raw'],c['raw'],d['raw']))
    def cuecode(x): return 400+x-280
    episodes=[]
    for q,color,r in rows[0]:
        episodes.extend([(cuecode(OPEN),cuecode(cues(0,0)[color])),(q,220+r)])
    config=dict(habit=streams['interleaved'][::2],episodes=np.array(episodes),probe=probe,
                anchors=held,clues=cuecode(cues(0,0)),open=np.array(cuecode(OPEN)),
                ask=np.array(TARGET[chosen]),catalog=np.arange(220,280))
    for val in config.values(): extend(np.asarray(val).ravel())
    used=np.array(list(indexed))
    ids={k:np.vectorize(indexed.get,otypes=[np.int32])(v) for k,v in config.items()}
    assert all(np.array_equal(used[ids[k]],v) for k,v in config.items())
    save_ev(HERE,'example35',dict(text=texts[used],raw=raw[used],seed=seed,
            themes=np.array([v['title'] for v in scenes]),answers=truth[0,0,:,chosen],**ids))


def build(path):
    root='Silin-35-demo/'
    files=[HERE/(n+'.py') for n in FILES]+[HERE/'example35.npz',
           HERE.parent/'28/lab.py',HERE.parent/'30/results/projection.pt']
    members={p.relative_to(BASE).as_posix():p for p in files}
    members['README.md']=HERE/'QUICK.md'
    lines=[]
    with zipfile.ZipFile(path,'x') as z:
        def add(name,content):
            item=zipfile.ZipInfo(root+name,(2026,12,29,0,0,0))
            item.external_attr=0o100644<<16
            z.writestr(item,content,compress_type=zipfile.ZIP_DEFLATED)
        for name,p in sorted(members.items()):
            b=p.read_bytes()
            lines.append(hashlib.sha256(b).hexdigest()+'  '+name)
            add(name,b)
        add('FILES.sha256',('\n'.join(lines)+'\n').encode())
    with tempfile.TemporaryDirectory(prefix='silin35-quick-') as tmp:
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            z.extractall(tmp)
        folder=Path(tmp)/root
        for line in (folder/'FILES.sha256').read_text().splitlines():
            h,n=line.split('  ')
            assert hashlib.sha256((folder/n).read_bytes()).hexdigest()==h
        for scene in (4,3,9):
            subprocess.run([sys.executable,'-B','quick35.py','--scene',str(scene)],
                           check=True,cwd=folder/'research/35')
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    with Path(str(path)+'.sha256').open('x') as f: f.write(h+'  '+path.name+'\n')
    print(path,path.stat().st_size,h)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--prepare',action='store_true')
    cli.add_argument('--out',type=Path,default=BASE/'Silin-35-demo.zip')
    a=cli.parse_args()
    if a.prepare: prepare()
    else: build(a.out)
