"""Build the local, offline experiment bundle. No uploads or provider access."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import subprocess
import re
import sys
import tempfile
import zipfile

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
PREFIX='Silin-35'
PRIOR=('28/lab.py','28/corpus.json','28/results/encoded.npz','28/results/environment.json',
       '30/model.py','30/results/projection.pt','33/box33.py','34/material.json','34/cache.npz')
RAW={'main.npz','wide.npz','no_update.npz'}
EXT={'.py','.md','.json','.npz','.csv','.tsv','.sha256'}


def files(preflight):
    paths=[HERE.parent/name for name in PRIOR]
    # Only standalone historical distributions keep a copy of the article here.
    report = BASE / 'RESEARCH-35.md'
    if not preflight and report.is_file(): paths.append(report)
    for path in HERE.rglob('*'):
        if path.is_symlink() or not path.is_file(): continue
        rel=path.relative_to(HERE)
        if any(p.startswith('.') or p in ('__pycache__','replay','scratch') for p in rel.parts):
            continue
        if path.suffix not in EXT and path.name!='SHA256SUMS': continue
        if path.parent==HERE/'results' and path.suffix=='.npz' and path.name not in RAW:
            continue
        paths.append(path)
    return sorted(paths)


def archive(dest,preflight=False):
    lines=[]
    with zipfile.ZipFile(dest,'x') as z:
        def add(rel, data):
            path=PurePosixPath(rel)
            if path.is_absolute() or '..' in path.parts: raise ValueError(rel)
            entry=zipfile.ZipInfo(PREFIX+'/'+str(path),(2026,12,29,0,0,0))
            entry.external_attr=0o100644<<16
            kind=zipfile.ZIP_STORED if path.suffix in ('.npz','.pt') else zipfile.ZIP_DEFLATED
            z.writestr(entry,data,compress_type=kind)
        for p in files(preflight):
            assert p.resolve().is_relative_to(BASE)
            rel=p.relative_to(BASE).as_posix()
            data=p.read_bytes()
            if p.suffix not in ('.npz','.pt'):
                assert not re.search(rb'/(Users|Volumes)/|file:/{2}',data),rel
            lines.append(hashlib.sha256(data).hexdigest()+'  '+rel)
            add(rel,data)
        add('FILES.sha256',('\n'.join(lines)+'\n').encode())
    print('Assembled',len(lines),'files,',dest.stat().st_size,'bytes',flush=True)


def check(dest,folder,full):
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))
        z.extractall(folder)
    place=folder/PREFIX/'research/35'
    if full:
        subprocess.run([sys.executable,'-B','replay35.py','core','ports','late','more','focus'],
                       cwd=place,check=True)
    subprocess.run([sys.executable,'-B','verify35.py'],cwd=place,check=True)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser()
    p.add_argument('--preflight',action='store_true',help='Temporary sources-only bundle plus full refit')
    p.add_argument('--out',type=Path,default=BASE/'Silin-35-lab.zip')
    a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='silin35-check-') as temp:
        folder=Path(temp)
        dest=folder/'temporary.zip' if a.preflight else a.out
        archive(dest,a.preflight)
        check(dest,folder,a.preflight)
        if not a.preflight:
            h=hashlib.sha256(dest.read_bytes()).hexdigest()
            with Path(str(dest)+'.sha256').open('x') as f:
                f.write(h+'  '+dest.name+'\n')
            print(h,dest,flush=True)
