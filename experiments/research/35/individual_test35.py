"""A single process can take over, continue a timeline, and decline bad states."""
import time,tempfile,argparse
from individual35 import Individual
from joint35 import material
from corpus35 import t,np,Path,ROOT,OUT,SEEDS,save,texts,IX,TARGET,Bank,histories,json
from demo35 import InputProjection,encoder
from behavior35 import times
from network35 import normalize


def same(a,b):
    assert a.turn==b.turn and a.seed==b.seed and a.net.spec==b.net.spec
    for k,v in b._state().items(): assert t.equal(a._state()[k],v),k


def rejected(fn):
    try: fn()
    except (ValueError,TypeError): return
    raise AssertionError('Accepted invalid input')


@t.no_grad()
def restore(seed):
    code,stories,questions,readout,archive,_=material(seed,0)
    a=Individual(seed)
    row=stories['interleaved'][0]
    with tempfile.TemporaryDirectory(prefix='silin35-person-') as tmp:
        file=Path(tmp)/'me.npz'
        a.save(file)
        b=Individual.load(file)
        same(a,b)
        for x,y in row[:46]: a.commit(code[x],code[y])
        a.save(file)
        b=Individual.load(file)
        same(a,b)
        for x,y in row[46:]:
            a.commit(code[x],code[y])
            b.commit(code[x],code[y])
        same(a,b)
        a.save(file)
        with np.load(file,allow_pickle=False) as z: item=dict(z)
        assert set(item)=={'m','weights','P','cov','mu','center','decoder','meta'}
        assert set(json.loads(item['meta'].item()))=={'profile','version','turn','seed'}
        trouble=Path(tmp)/'bad.npz'
        for key,bad in [('P',-item['P']),('mu',item['mu'][...,:10]),
                        ('center',item['center']*np.nan)]:
            np.savez(trouble,**{**item,key:bad})
            rejected(lambda:Individual.load(trouble))
        catalog=a.reply_codes(code[np.r_[220+np.arange(60),archive]])
        q=code[questions]
        ref=b.clone()
        before=b.forecast(q)
        # A and the Memory decision should agree with the original B port.
        direct=b.net.ask(q[None],catalog)
        check=b.match(before.contribution,catalog)
        assert t.equal(direct.A[0],before.whole) and t.equal(direct.B[0],before.contribution)
        assert t.equal(direct.scores[0],check.scores)
        assert t.equal(direct.choice[0],check.choice)
        assert (b.match(before.contribution,catalog[:0]).choice==-1).all()
        assert t.allclose(b.match(before.contribution,catalog.flip(0)).scores.flip(-1),
                          check.scores,atol=2.e-6,rtol=0)
        for view in before:
            assert set(view.unique().tolist())<={-1.,0.,1.}
        after=b.forecast(q)
        assert all(t.equal(x,y) for x,y in zip(before,after))
        same(ref,b)
        rejected(lambda:b.commit(q[0],q[1]*.1))
        rejected(lambda:b.commit(q[0],q[1,:20]))
        rejected(lambda:b.commit(q[:2],q[1:3]))
        rejected(lambda:b.match(before.contribution,torch_bad(catalog)))
        same(ref,b)
        a.commit(q[0],code[readout[0]])
        b.commit(q[0],code[readout[1]])
        assert a.turn==b.turn==93 and ref.turn==92
        assert not t.equal(a.net.weights,b.net.weights)
        assert not t.equal(a.relative.cov,b.relative.cov)
        same(Individual.load(file),ref)
        size=sum(v.numel()*v.element_size() for v in ref._state().values())
        return dict(bytes=size,archive_rows=len(catalog),disk_bytes=file.stat().st_size,
                    forecast_shapes=[list(x.shape) for x in before],turn=ref.turn)

def torch_bad(y):
    z=y.clone()
    z[0,0]=float('inf')
    return z

def threshold_check():
    bank=Bank()
    report=[]
    for seed in SEEDS:
        adapter=InputProjection(seed)
        one=t.stack([adapter(x) for x in bank.raw])
        batch=bank.project(seed,1024,True)
        for i,j in t.nonzero(one!=batch).tolist():
            m=Individual(seed)
            for u,v in histories(seed)[0][0]: m.commit(batch[u],batch[220+v])
            content=m.reply_codes(batch[220:])
            outcomes=[]
            for x in (batch[i],one[i]):
                snap=m.forecast(x)
                d=m.match(snap.contribution,content)
                outcomes.append(dict(top_index=int(d.scores.argmax()),proposed=int(d.choice[0]),
                                     top=float(d.top[0]),margin=float(d.margin[0])))
            report.append(dict(seed=seed,row=i,cell=j,batch=int(batch[i,j]),
                               single=int(one[i,j]),outcomes=outcomes))
    return report

def benchmark(out,use_text):
    seed=19
    code,streams,questions,readout,extra,_=material(seed,0)
    person=Individual(seed)
    for x,y in streams['interleaved'][0]: person.commit(code[x],code[y])
    archive=person.reply_codes(code[np.r_[np.arange(220,280),extra]])
    adapter=InputProjection(seed)
    def fresh(i): return code[120+i%60]
    def work(i):
        snap=person.forecast(fresh(i))
        return person.match(snap.contribution,archive)
    w=person.clone()
    report=dict(one_predict=times(lambda i:person.forecast(fresh(i)),500),
                predict_match76=times(work,500),
                commit=times(lambda i:w.commit(code[i%60],code[220+i%60]),300),
                units='us',cpu_threads=t.get_num_threads(),learned=92)
    if use_text:
        enc=encoder()
        words=texts()
        def all_steps(i):
            snap=person.forecast(adapter(enc(words[i%60+120])))
            return person.match(snap.contribution,archive)
        report['text_to_choice76']=times(all_steps,240)
    save(out,report)
    print(report)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser()
    p.add_argument('--timing',type=Path)
    p.add_argument('--with-encoder',action='store_true')
    a=p.parse_args()
    if a.timing: benchmark(a.timing,a.with_encoder)
    else:
        r={str(s):restore(s) for s in SEEDS}
        r['rounding']=threshold_check()
        save(OUT/'individual.json',r)
        print(r['19'],r['rounding'])
