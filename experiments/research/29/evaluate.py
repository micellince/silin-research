"""Frozen-state evaluation for study 29. Every test prompt starts at round 80."""
from model import HERE, Trial, RUNS, data, coordinates, t, unit, tri
from train import MODELS, DEST
from probes import CHANGE, FILL
from score import (doubled, step, lookup, branches, collect, metrics, mean_rows,
                   B, SEEDS, OUT, np, json, Encoder, digest)


def write(name, obj):
    (DEST/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def extra_messages():
    # Fixed variants of the synthetic recency questions, never seen in training.
    texts = sorted({'记下了。',*(s for _,old,new in CHANGE for s in old+new),
                   *(s for pair in FILL for s in pair)})
    path = HERE/'probe_inputs.npz'
    if not path.exists():
        enc = Encoder()
        np.savez_compressed(path, texts=texts, emb=np.stack([enc(x).numpy() for x in texts]))
    with np.load(path) as f:
        assert f['texts'].tolist()==texts
        return dict(zip(texts,t.from_numpy(f['emb'].copy())))


def rate(v):
    return v.double().mean().item()


def test_ranks(d,s):
    # Forced ranking, no confidence threshold selected on test.
    ix = d.spans['test']
    return mean_rows(metrics(d,ix,doubled(s),[-9]*len(SEEDS))[1])


def bottleneck(d):
    ix = d.spans['test']
    basis,s = coordinates(d)
    q, keys = d.raw[:,ix,0], d.lookup['raw']
    base = dict(raw=test_ranks(d,lookup(q,keys)),
                centered=test_ranks(d,lookup(q-d.mu,keys-d.mu)))
    train = d.raw[:,:60].reshape(-1,512) - d.mu
    base['training_rank_tol_1e-5'] = int((s>1e-5).sum())
    base['distinct_train_messages'] = int(train.unique(dim=0).shape[0])
    for side in [6,12]:
        p = basis[:,:side**2].contiguous()
        z = unit((d.raw-d.mu)@p)*side
        c = tri(z)
        def energy(x):
            return float((x@p).double().square().sum()/x.double().square().sum())
        base[str(side**2)] = dict(train_energy=energy(train),question_energy=energy(q-d.mu),
            train_active=rate(c[:,:60]!=0),question_active=rate(c[:,ix,0]!=0),
            float=test_ranks(d,lookup(z[:,ix,0],z[d.owner,d.date,0])),
            tri=test_ranks(d,lookup(c[:,ix,0],c[d.owner,d.date,0])))
    return base


def reorder(net,d,h,extra):
    def encode(strings):
        raw = t.stack([extra[x] for x in strings])
        return doubled(tri(unit((raw-d.mu)@d.inproj)*d.ins))
    ok = encode(['记下了。']*2)
    noise = [(encode([x]*2),encode([y]*2)) for x,y in FILL]
    rows = []
    for probe,old,new in CHANGE:
        oldrow = {81:86,82:90}[probe]
        labels = doubled(d.gold[:,[oldrow-1,probe-1]].float().argmax(-1))
        q = doubled(d.code[:,probe-1,0])
        inputs = (encode(old),encode(new))
        assert (inputs[0]!=inputs[1]).any(1).all()
        results = []
        for direction in [(1,0),(0,1)]:
            cur = h.clone()
            for i in direction:
                cur = net.advance(cur,inputs[i])[0]
                cur = net.advance(cur,ok)[0]
            parts = []
            for delay in range(len(noise)+1):
                _,signal,code,_ = step(net,cur,q)
                s = lookup(code,d.keys).gather(1,labels)
                parts.append((s[:,1]-s[:,0],tri(cur),signal,code))
                if delay<len(noise):
                    for event in noise[delay]:
                        cur = net.advance(cur,event)[0]
            results.append(parts)
        for delay,(l,r) in enumerate(zip(*results)):
            for j in range(B):
                rows.append(dict(probe=probe,subject='AB'[j%2],seed=SEEDS[j//2],delay=delay,
                    old_last_margin=float(l[0][j]),new_last_margin=float(r[0][j]),
                    correct_both=bool((l[0][j]<0)&(r[0][j]>0)),
                    wrong_both=bool((l[0][j]>0)&(r[0][j]<0)),
                    changed=[int((l[k][j]!=r[k][j]).sum()) for k in (1,2,3)]))
    summary = []
    for delay in range(len(noise)+1):
        group = [x for x in rows if x['delay']==delay]
        summary.append(dict(delay=delay,n=len(group),both=sum(r['correct_both'] for r in group),
                      reverse=sum(r['wrong_both'] for r in group),
                      avg_bits=np.mean([r['changed'] for r in group],0).tolist(),
                      ident=sum(r['changed'][-1]==0 for r in group),
                      improved=sum(r['new_last_margin']>r['old_last_margin']+1e-6 for r in group)))
    return summary, rows


def chronological(net,d):
    h = t.zeros(B,net.n)
    codes, states = [], [h]
    for x in doubled(d.code[:,:80]).flatten(1,2).unbind(1):
        h,signal,code,pred = step(net,h,x)
        states.append(h)
        assert t.equal(signal,tri(signal)) and t.equal(code,tri(code))
        codes.append(code)
    all_h = t.stack(states)
    visible = tri(all_h)
    if not net.mode.startswith('F'):
        assert t.equal(all_h,visible)
    if net.mode=='T73':
        assert visible.count_nonzero()==0
    prev,cur = visible[:-1],visible[1:]
    stats = dict(nonzero=rate(cur!=0),change=rate(cur!=prev),
                 write_from_zero=rate((prev==0)&(cur!=0)),flip=rate(cur*prev<0),
                 ever_active=rate((cur!=0).any(0)))
    return h,t.stack(codes,1)[:,::2],stats


def run(net,d,extra):
    h,training,activity = chronological(net,d)
    train,dev,ix = [d.spans[x] for x in ('train','dev','test')]
    fitted = mean_rows(metrics(d,train,lookup(training[:,train],d.keys),[-9]*len(SEEDS))[1])
    cut,valid,_ = metrics(d,dev,lookup(training[:,dev],d.keys))
    tr = branches(net,d,h,ix)
    scores = lookup(collect(tr),d.keys)
    _,rows,res = metrics(d,ix,scores,cut)
    zero = lookup(collect(branches(net,d,t.zeros_like(h),ix)),d.keys)
    _,zrows,zres = metrics(d,ix,zero,cut)
    avg = mean_rows(rows)
    changes,probes = reorder(net,d,h,extra)
    result = dict(train=fitted,dev=mean_rows(valid),cut=cut,test=avg,per_seed=rows,
                  clear=mean_rows(zrows),clear_changes=rate(res['order'][:,:,0]!=zres['order'][:,:,0]),
                  state=activity,reversal=changes,params={k:p.numel()//B for k,p in net.named_parameters()})
    if net.pool:
        s = t.stack([a[1] for a in tr])
        blocks = s.reshape(-1,6,2,6,2).permute(0,1,3,2,4).reshape(-1,4)
        varying = blocks.amin(1)!=blocks.amax(1)
        cancel = (blocks.sum(1)==0)&varying
        result['pool'] = dict(groups=len(blocks),varying=rate(varying),
                            mixed_signs=rate((blocks.amin(1)<0)&(blocks.amax(1)>0)),
                            cancel_to_zero=rate(cancel),values=blocks.mean(1).unique().tolist())
    return result,res['scores'].numpy(),probes


@t.inference_mode()
def evaluate():
    extra = extra_messages()
    original = np.load(OUT/'scores.npz')['F']
    original_probe = json.loads((OUT/'recency.json').read_text())['by_delay']
    fit = json.loads((DEST/'fit.json').read_text())
    out = dict(geometry=bottleneck(data('tile')),probe_sha=digest(HERE/'probe_inputs.npz'),runs={})
    print('grid mode  R1     R3    both  clear  move   changes')
    scores,probes = {},{}
    for grid,mode in RUNS:
        key = grid+'_'+mode
        net = Trial(grid,mode)
        net.load_state_dict(t.load(MODELS/(key+'.pt'),map_location='cpu',weights_only=True))
        net.eval()
        result,scores[key],probes[key] = run(net,data(grid),extra)
        if key=='tile_F73':
            out['max_baseline_difference'] = float(np.max(np.abs(scores[key]-original)))
            assert out['max_baseline_difference']<1e-5
            assert result['reversal']==original_probe
        assert result['params']==fit['trials'][key]['params']
        out['runs'][key] = result
        info = result['test']
        print(f'{key:11}',*(f'{100*r:5.1f}' for r in [info['r1'],info['r3'],info['pair'],
                  result['clear']['r1'],result['state']['change']]),result['reversal'][0]['both'])
    write('report.json',out)
    write('reversals.json',probes)
    np.savez_compressed(DEST/'scores.npz',**scores)


if __name__=='__main__':
    evaluate()
