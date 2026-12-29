"""Re-check all saved decisions and optionally refit from the 6x6 starting models."""
from trial import (inputs,material,reverse,OUT,HERE,Data,STARTS,GROUPS,t,avg,
                   SEEDS,unit,json,np,frozen,save,digest)
from experiment import (pad,input_code,doubled,metrics,mean_rows,distances,
                        keys,start,episode,clone,grow,grow_optimizer)
from growth import layout,matrix,encode,load
from lab import Encoder
import tempfile
import subprocess
import sys
import shutil


def test_identity(d):
    # Exercise nonzero moments at the fork, not just random startup.
    one=episode(*start('birth'),d,0,'decoder')
    net,opt,h,_=episode(*one[:3],d,1,'decoder')
    fork=load(OUT/'birth_fork.pt')
    assert all(t.equal(v,fork.state_dict()[k]) for k,v in net.state_dict().items())
    assert t.equal(h,t.load(OUT/'birth_fork.pt',weights_only=True)['h'].float())
    for side in (9,12):
        base,opt0,h0=clone(net,opt,h)
        grown=grow(base,side,12)
        opt1=grow_optimizer(opt0,base,grown)
        assert all(v['lr']==w['lr'] for v,w in zip(opt0.param_groups,opt1.param_groups))
        for a,b in zip(base.parameters(),grown.parameters()):
            for k,v in opt0.state.get(a,{}).items():
                new=opt1.state[b][k]
                if v.ndim==0:
                    assert t.equal(v,new)
                else:
                    block=new[tuple(slice(n) for n in v.shape)]
                    assert t.equal(block,v) and new.count_nonzero()==v.count_nonzero()
        if side>9:
            assert t.equal(matrix(pad(h0,12),12)[...,2:11,2:11],matrix(h0,9))
        assert all(not p.requires_grad for p in grown.teacher.parameters())
        assert grown.memory.w.shape==(10,side**2,144)
    print('OK: common fork, live state, Adam buffers, learning rates, teacher and cell IDs.')


@t.no_grad()
def prefix_study(d,net,h,limited):
    # Post-hoc, no new training. Is the effect in the first 81 readout
    # columns or only seen when scoring all the newly assigned key bits?
    ix=d.spans['test']
    x=doubled(input_code(d.raw[:,ix,0],net.side,limited))
    key=net.query(h.expand_as(x),x)[2]
    bank=keys(d,net.decoder_side)
    def rate(s):
        return mean_rows(metrics(d,ix,s,[-9]*len(SEEDS))[1])['r1']
    sizes=t.tensor([min(net.decoder_side,6+3*min(3,int(a)//16)) for a in d.date])
    mixed=t.empty(len(x),len(ix),len(bank))
    for dim in sorted(set(sizes.tolist())):
        sl=sizes==dim
        mixed[:,:,sl]=distances(key[:,:,:dim*dim],bank[sl,:dim*dim])
    return dict(full=rate(distances(key,bank)),
                first81=rate(distances(key[:,:,:81],bank[:,:81])),
                historical_width=rate(mixed))


def compare():
    assert inputs()==json.loads((OUT/'lock.json').read_text())
    d=Data()
    test_identity(d)
    r=json.loads((OUT/'previous.json').read_text())
    z=json.loads((OUT/'new.json').read_text())
    after=json.loads((OUT/'fit.json').read_text())
    s=np.load(OUT/'scores.npz')
    c=np.load(OUT/'new_scores.npz')
    items,v=material()
    prefix={}
    for base in STARTS:
        prefix[base]={}
        for group in GROUPS:
            ident=base+'_'+group
            net,h,obs,scores=frozen(d,base,group)
            assert obs==r[base][group] and np.array_equal(scores.numpy(),s[ident])
            result,mat=reverse(net,h,GROUPS[group][1],items,v)
            assert result==z[base][group]
            assert all(np.array_equal(a,c[ident+'_'+lag]) for lag,a in mat.items())
            assert all(val['key_collisions']==0 and val['dead_input_pairs']==0 for val in result.values())
            if group!='fixed6':
                prefix[base][group]=prefix_study(d,net,h,GROUPS[group][1])
            for record in after[base][group]:
                assert record['body_delta']>0 and record['decoder_delta']>0
                if record['check']:
                    assert sum(record['check']['prior_grid_changes'])==0
            if group.startswith('joint') or group=='decoder':
                assert after[base][group][-1]['new_output_activity']>0
    if (OUT/'readout.json').exists():
        assert prefix==json.loads((OUT/'readout.json').read_text())
    else:
        save('readout.json',prefix)
    print('OK: 15 checkpoints, every legacy score, all 32-topic scores, prefixes and collision checks.')


def source_files():
    ret=[HERE.parent/name for name in inputs() if not name.endswith('.pt') or name.startswith('30/')]
    ret+=[HERE.parent/'30'/'smoke.npz',HERE/'verify31.py',HERE/'fresh.npz',
          HERE/'personal31.py',HERE/'test_personal31.py',HERE.parent/'28'/'requirements.txt']
    return ret


def refit():
    with tempfile.TemporaryDirectory() as tmp:
        project=type(HERE)(tmp)
        for path in source_files():
            copy=project/path.relative_to(HERE.parent)
            copy.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,copy)
        run=project/'31'
        for args in (['experiment.py'],['trial.py','--lock'],['trial.py']):
            subprocess.run([sys.executable,'-B',*args],cwd=run,check=True,stdout=subprocess.DEVNULL)
        for p in (run/'results').glob('*.pt'):
            a,b=[t.load(path,map_location='cpu',weights_only=True) for path in (p,OUT/p.name)]
            assert t.equal(a['h'],b['h'])
            assert all(t.equal(v,b['weights'][k]) for k,v in a['weights'].items())
        for name in ('fit','previous','new'):
            assert (run/'results'/(name+'.json')).read_bytes()==(OUT/(name+'.json')).read_bytes()
        for name in ('new_scores','scores'):
            a,b=[np.load(p/(name+'.npz')) for p in (run/'results',OUT)]
            assert all(np.array_equal(a[k],b[k]) for k in b.files)
        print('OK: clean offline refit reproduced all weights, states and scores.')


if __name__=='__main__':
    if (OUT/'post.json').exists():
        for k,v in json.loads((OUT/'post.json').read_text()).items():
            assert digest(HERE/k)==v,k
    compare()
    if '--encoder' in sys.argv:
        enc=Encoder()
        with np.load(HERE/'fresh.npz') as f:
            for s,v in zip(f['texts'].tolist(),f['raw']):
                assert np.array_equal(enc(s).numpy(),v)
        print('OK: all new text embeddings replicated with the local encoder.')
    if '--refit' in sys.argv:
        refit()
