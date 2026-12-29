"""Offline verification. No ongoing user process or personal archive is accessed."""
from challenge import TESTS, probe, initial, check_lock, held_material, SEEDS, N, OUT, ROOT
from assess import official, base_probes
from diagnose import generate
from material import Data, extras, np, t, json, digest, Encoder
from model import Silin, load, DECAY, tri, objective, unit, distances, learn_one
from personal import initialize, PersonalMemory
from pathlib import Path
from tempfile import TemporaryDirectory
import sys


def isolated(d):
    s=Silin([19])
    x,y=d.code[:1,:1].unbind(2)
    for a,b in zip(s.online.parameters(),s.teacher.parameters()):
        assert a.data_ptr()!=b.data_ptr() and not b.requires_grad and t.equal(a,b)
    h=s.blank()
    s.online.bias.data.add_(.5)
    old=[p.clone() for p in s.teacher.parameters()]
    s.update_teacher()
    for prev,a,b in zip(old,s.online.parameters(),s.teacher.parameters()):
        assert t.allclose(prev*DECAY+(1-DECAY)*a,b)
    assert not s.target(h.requires_grad_(),x.requires_grad_(),y).requires_grad
    # Explicitly verify that the teacher receives no gradients. Altering
    # its entire state cannot affect inference or the actual next state.
    m=load(OUT/'mixed.pt').subset([0])
    before=m.query(h,x)
    observed=m.observe(h,x,y)
    with t.no_grad():
        for p in m.teacher.parameters():
            p.fill_(3.)
    assert all(t.equal(a,b) for a,b in zip(before,m.query(h,x)))
    assert t.equal(m.observe(h,x,y),observed)
    # Replace the forecast in the normal path. The decoder has no other input.
    predicted=before[1].detach()
    hook=m.predictor.register_forward_hook(lambda _m,_x,_y:predicted)
    try:
        assert t.equal(m.query(t.ones_like(h),-x)[2],m.memory(predicted))
    finally:
        hook.remove()
    objective(before[1],m.target(h,x,y)).sum().backward()
    assert all(p.grad is None for p in m.teacher.parameters())
    assert any(p.grad is not None and p.grad.abs().max()>0 for p in m.predictor.parameters())
    assert all(p.grad is None for p in m.memory.parameters())
    # Independent personal learners produce identical updates whether
    # evaluated in a batch or separately. Only the same member is compared.
    pair=load(OUT/'full.pt').subset([0,1])
    person=pair.subset([0])
    x,y=d.code[:,5:6].unbind(2)
    old=[v.detach().clone() for v in person.predictor.parameters()]
    old_read=person.memory.w.detach().clone()
    expected=person.observe(person.blank(),x[:1],y[:1])
    h1,err=learn_one(person,person.blank(),x[:1],y[:1])
    h2,_=learn_one(pair,pair.blank(),x,y)
    assert t.equal(expected,h1) and t.equal(h1,h2[:1])
    assert any(not t.equal(u,v) for u,v in zip(old,person.predictor.parameters()))
    assert t.equal(old_read,person.memory.w)
    for a,b in zip(person.parameters(),pair.parameters()):
        assert t.allclose(a,b[:1],atol=1e-6)
    assert all(t.equal(a,tri(a)) and a.shape==(1,1,36) for a in (*before,observed,h1))


def homes(encoder):
    with TemporaryDirectory() as tmp:
        a,b=Path(tmp)/'local-a',Path(tmp)/'local-b'
        for path in (a,b):
            initialize(path)
        db=lambda p: p/'memory30.sqlite3'
        hash_b=digest(db(b))
        def read(path):
            return PersonalMemory(path,encoder)
        with read(a) as m:
            assert m.recall('这回布景最后定了哪个地方？')['abstain']
            m.commit('拍照的地方定在灯塔。','记下了。',True)
            m.commit('拍照的地方改到小山坡。','明白了。',True)
            assert m.status()['turns']==2
            saved=m.recall('这回布景最后定了哪个地方？',True)
        old=digest(db(a))
        q='这回布景最后定了哪个地方？'
        with read(a) as m:
            assert saved==m.recall(q,True) and digest(db(a))==old
            assert not saved['executable'] and saved['abstain']
            try:
                m.teach(q,999)
            except ValueError:
                pass
            else:
                raise AssertionError('Missing reference accepted')
            assert digest(db(a))==old
            m.teach(q,2)
        with read(a) as m:
            v=m.recall(q,True)
            assert v['ref']==2 and m.source(v['ref'])['text']=='拍照的地方改到小山坡。'
            assert m.status()['lessons']==1 and not v['executable']
            assert all(set(map(int,np.array(z).flatten()))<={-1,0,1} for z in v['maps'].values())
            m.commit('刚下了一场雨。','地上湿了。')
            assert m.status()['records']==2 and m.status()['turns']==3
        assert digest(db(b))==hash_b
        with read(b) as m:
            assert m.status()['turns']==0 and m.recall(q)['abstain']
        try:
            initialize(a)
        except FileExistsError:
            pass
        else:
            raise AssertionError('Overwrite permitted')


def verify():
    check_lock()
    files=json.loads((OUT/'postlock.json').read_text())
    for name,sha in files.items():
        assert digest(ROOT/name)==sha,name
    d=Data()
    axis=t.load(OUT/'projection.pt',weights_only=True)
    assert t.equal(axis['center'],d.mu) and t.equal(axis['basis'],d.proj)
    isolated(d)
    raw=np.load(OUT/'evidence.npz')
    old=json.loads((OUT/'assessment.json').read_text())
    for name in old:
        mode={'online':'full','mixed_online':'mixed'}.get(name,name)
        net,h,r,arr=official(d,mode,mode!=name)
        with t.no_grad():
            r['old_reversal']=base_probes(net,h,d)
        assert r==old[name],name
        for k,v in arr.items():
            assert np.array_equal(raw[name+'_'+k],v.numpy())
        # Reordering held-out questions is harmless. Actual test replies
        # can be removed entirely and are never needed for recall.
        with t.no_grad():
            x=d.code[:,80:,0].repeat(len(SEEDS),1,1)
            q=x.flip(1)
            z,p,c=net.query(h.expand_as(q),q)
            assert t.equal(c.flip(1),arr['code'])
            assert t.equal(p.flip(1),arr['predicted'])
            assert t.equal(c,net.memory(p))
            for v in (h,z,p,c):
                assert v.shape[-1]==N and t.equal(v,tri(v))
    print('OK: data locks, EMA, causal path, person isolation, 9 legacy replay variants')
    items=held_material(d)
    ca=json.loads((OUT/'challenge.json').read_text())['runs']
    cs=np.load(OUT/'challenge_scores.npz')
    diagnostics=generate()
    assert diagnostics==json.loads((OUT/'diagnostics.json').read_text())
    for mode in TESTS:
        r,mat=probe(*initial(d,mode),items,extras(d))
        assert r==ca[mode]
        assert diagnostics[mode]['all4']==r['0']['all4']
        for k,v in mat.items():
            assert np.array_equal(v.numpy(),cs[mode+'_'+k])
    print('OK: all 11 order challenges including all scalar scores and post-lock diagnostics')
    with np.load(ROOT/'smoke.npz') as f:
        frozen=dict(zip(f['strings'].tolist(),t.from_numpy(f['emb'])))
    homes(lambda s:frozen[s])
    print('OK: local Memory persistence, explicit teaching, abstention and independent SQLite files')
    if '--encoder' in sys.argv:
        enc=Encoder()
        for path in (ROOT/'smoke.npz',ROOT/'school.npz',ROOT/'heldout.npz'):
            with np.load(path) as f:
                for s,v in zip(f['strings'].tolist(),f['emb']):
                    assert np.array_equal(enc(s).numpy(),v)
        homes(enc)
        print('OK: local encoder reproduced all new encodings exactly')


if __name__=='__main__':
    verify()
