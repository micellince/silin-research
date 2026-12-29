"""Post-hoc cross-topic controls, letter-for-letter trace and local CPU benchmark."""
from evaluate32 import *
import platform
import time
import argparse


@t.no_grad()
def crossed(out=OUT):
    # Evaluate every off-diagonal pairing of a topic's A with another topic's
    # candidates. Preserve the query type, history order and individual.
    result={}
    with np.load(OUT/'trace.npz') as f:
        a=t.from_numpy(f['a']).float()
        k=t.from_numpy(f['keys']).float()
    for m in (*MODES,'feedback'):
        head=read_head('birth','ternary' if m=='feedback' else m)
        rows=[]
        for offset in range(N):
            x=arrange(a).roll(offset,2).reshape_as(a)
            s=head(x,k,feedback=(m=='feedback'))['scores']
            if offset==0:
                with np.load(OUT/'scores.npz') as z:
                    assert np.array_equal(arrange(s).numpy(),z['birth_hold_0_'+m])
            stats,hits,ok=summary(s)
            rows.append(dict(one=stats['one'],all4=stats['all4'],
                             by_topic=hits.double().mean((0,1,3)).tolist()))
        sample=np.array([r['by_topic'] for r in rows])
        shift=sample[0]-sample[1:].mean(0)
        result[m]=dict(correct_one=rows[0]['one'],off_one=sample[1:].mean(),
            correct_all4=rows[0]['all4'],off_all4=np.mean([r['all4'] for r in rows[1:]]),
            topics_better_equal_worse=[int(b.sum()) for b in (shift>1e-12,abs(shift)<=1e-12,shift< -1e-12)],
            rows=rows)
    save(out/'crossed.json',result)
    return result


@t.inference_mode()
def timing():
    # Excludes construction, disk, encoding, database and any prompt/model.
    with np.load(OUT/'trace.npz') as f:
        a=t.from_numpy(f['a']).float()[:1,:1].contiguous()
        keys=t.from_numpy(f['keys']).float()[:1,:1].contiguous()
    result=dict(arch=platform.machine(),python=platform.python_version(),torch=str(t.__version__),
                threads=t.get_num_threads(),warmup=100,queries=1200,unit='microseconds',results={})
    for mode in ['direct','ternary','feedback']:
        name='ternary' if mode=='feedback' else mode
        h=Head(name,seeds=(19,)).eval()
        h.load_state_dict({k:v[:1].clone() for k,v in read_head('birth',name).state_dict().items()})
        def f():
            return h.choose(a,keys,feedback=(mode=='feedback'))['choice'].item()
        for _ in range(100):
            f()
        durations=[]
        for _ in range(1200):
            before=time.perf_counter_ns()
            f()
            durations.append((time.perf_counter_ns()-before)/1000)
        result['results'][mode]=dict(zip(('p50','p95','p99'),np.percentile(durations,[50,95,99]).tolist()))
    return result


def trace(topic=1,person=1):
    if not 1<=topic<=32 or not 1<=person<=P:
        raise ValueError('topic 1..32, person 1..10')
    from growth import layout
    names=json.loads((ROOT/'holdout.json').read_text())
    row=names[topic-1]
    print(row)
    with np.load(OUT/'scores.npz') as s,np.load(OUT/'trace.npz') as z:
        for order in (0,1):
            for qi in (0,1):
                idx=(order*N+topic-1)*2+qi
                print('XY' if not order else 'YX',row['first' if qi else 'now'])
                for stage,side in [('a',9),('ternary_b',12),('ternary_q',15)]:
                    grid=z[stage][person-1,idx][layout(side).numpy() if side!=12 else np.arange(144).reshape(12,12)]
                    print(stage)
                    for line in grid:
                        print(' '.join('−·+'[i+1] for i in line))
                for m in ('direct','ternary','feedback'):
                    print(m,s['birth_hold_0_'+m][person-1,order,topic-1,qi].tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trace',type=int)
    p.add_argument('--person',type=int,default=1)
    p.add_argument('--time',action='store_true')
    args=p.parse_args()
    if args.trace is not None:
        trace(args.trace,args.person)
    elif args.time:
        result=timing()
        print(result)
        if not (OUT/'timing.json').exists():
            save(OUT/'timing.json',result)
    else:
        for key,detail in crossed().items():
            print(key,{k:v for k,v in detail.items() if k!='rows'})
