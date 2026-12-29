"""Offline verification and optional clean reproduction in a temporary folder."""
import sys, subprocess, shutil, tempfile, argparse
from concurrent.futures import ThreadPoolExecutor
from code34 import OUT, HERE, R, np, t, json, paths, lock, Path, values, b
from run34 import prepare, circuit, CASES
from audit34 import audit


def verify():
    assert lock()==json.loads((OUT/'inputs.json').read_text())
    metrics=json.loads((OUT/'metrics.json').read_text())
    metrics['off64_42']=json.loads((OUT/'off64.json').read_text())
    for name,row in metrics.items():
        ans=audit(OUT/(name+'.npz'))
        for aspect,result in ans.items():
            for k,v in result.items():
                assert v==row[aspect][k]['rate'],(name,aspect,k,v)
    # Original 33 vs 34 must match in the default setting for both passes.
    hist,ref,*_=values(9)
    a,bnet=b.Box(9),prepare(9,'g',0)
    b.fit(a,hist[0])
    with circuit(.42):
        b.fit(bnet,hist[0])
    for key,val in a.state_dict().items():
        assert t.equal(val,bnet.state_dict()[key]),key
    # A disabled sequential state must eliminate the order signal.
    for n in [32,64]:
        row=metrics[f'off{n}_42']['order']
        assert row['matched']['rate']==.5 and row['exact']==1
    print('Independent integer audit passed, all 12 cases. Default training matches 33 exactly.',flush=True)
    for name in ['measure34.py','sketch34.py','delta34.py','width34.py']:
        subprocess.run([sys.executable,'-B',name],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    print('Saved readouts, streaming baseline and difference checks match.',flush=True)


def refit():
    with tempfile.TemporaryDirectory() as tmp:
        fresh=Path(tmp)
        for src in [*paths(),HERE/'off64.py']:
            dst=fresh/src.relative_to(R)
            dst.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src,dst)
        work=fresh/'34'
        def launch(cmd):
            subprocess.run([sys.executable,'-B',*cmd],cwd=work,check=True,stdout=subprocess.DEVNULL)
            print('Reproduced',*cmd,flush=True)
        launch(['run34.py','--seal'])
        commands=[['run34.py','g9_42','g16_42','g32_42','g64_42'],
                  ['run34.py','g32_30','g64_30','off32_42'],
                  ['run34.py','g32_54','g64_54'],
                  ['run34.py','r32_42','r64_42'],['off64.py']]
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(launch,commands))
        count=0
        for case in [*CASES,'off64_42']:
            path=OUT/(case+'.npz')
            with np.load(path) as a,np.load(work/'results'/path.name) as b2:
                assert set(a.files)==set(b2.files)
                for key in a.files:
                    x,y=a[key],b2[key]
                    assert x.dtype==y.dtype and np.array_equal(x,y),(case,key)
                    count+=1
        print('Clean run, identical arrays:',count,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--refit',action='store_true')
    args=p.parse_args()
    verify()
    if args.refit:
        refit()
