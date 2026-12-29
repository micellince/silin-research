"""Independent reconstruction of C margins, matched cohorts, and collateral effects."""
from plastic35 import (HERE, PATHS, STEPS, METHODS, HALF_LIFE, SEEDS, Path, argparse,
                       np, t, material, TARGET)
from corpus35 import unpack, save, OUT
from individual35 import Individual


def verify(ev):
    assert tuple(ev['seeds']) == SEEDS and tuple(ev['methods']) == METHODS
    assert tuple(ev['paths']) == PATHS and tuple(ev['steps']) == STEPS
    assert int(ev['half_life']) == HALF_LIFE
    margin = ev['margin']
    assert margin.shape == (5,3,2,2,3,9,2,2,8,2)
    # At zero all arms agree. The short counterexample has exactly the same
    # history as the reversed stream through its eighth new observation.
    for key in ('margin','row','fact_choice','fact_gate','fact_change','fact_between','mass'):
        v = ev[key]
        assert np.array_equal(v[:,:,:,:,1,:3], v[:,:,:,:,2,:3]), key
        assert (v[:,:,:,:,:,0] == v[:,:,:,:,0:1,0]).all(), key
    assert np.array_equal(ev['row'][:,:,:,:,:,0,0], ev['row'][:,:,:,:,:,0,1])
    weights = np.array([92 * 2**(-n/32) + sum(2**(-j/32) for j in range(n)) for n in STEPS])
    assert np.allclose(ev['mass'].sum(-1), weights, atol=1e-10, rtol=0)
    assert (ev['batch'] < [1e-10,2e-6,3e-6,5e-5]).all()
    with np.load(OUT/'stream/evidence.npz', allow_pickle=False) as master:
        trusted = master['margin'][:,:,:,:,:,:,2]
        current = np.take(margin[:,:,:,:,:2,:,0], [STEPS.index(i) for i in (0,32,64)], axis=5)
        assert np.array_equal(trusted, current), float(np.max(abs(trusted-current)))
    # Decode from signed bits only. Recompute cosines in float64 and compare
    # with the original float32 scores. A sign must pass the same epsilon test.
    assert ev['C'].dtype == np.uint8 and ev['C'].shape[1] == 64
    assert ev['row'].shape == (5,3,2,2,3,9,2,32)
    full = unpack(ev['C'].reshape(-1,2,32).transpose(1,0,2), 256)
    maxdiff = 0.
    for i, seed in enumerate(SEEDS):
        person = Individual(seed)
        for j in range(3):
            code, streams, tests, forms, _, truth = material(seed,j)
            assert np.array_equal(truth[:, TARGET], ev['truth'][i,j])
            assert not (set(tests) & set(streams['habit'][:,:,0].ravel()))
            assert not (set(forms) & set(streams['habit'][:,:,1].ravel()))
            assert np.array_equal(streams['habit'][:2,:,1]^1, streams['habit'][2:,:,1])
            symbols = full[ev['row'][i,j]].astype(np.float64)
            ref = person.reply_codes(code[forms]).numpy().astype(np.float64)
            unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)
            sim = (unit(symbols) @ unit(ref).T).reshape(2,2,3,9,2,2,8,2,4,2)
            score = (sim[...,0] - sim[...,1]).mean(-1)
            maxdiff = max(maxdiff, float(np.max(np.abs(score-margin[i,j]))))
            assert np.array_equal(score > 1e-6, margin[i,j] > 1e-6)
            assert np.array_equal(score < -1e-6, margin[i,j] < -1e-6)
    assert maxdiff < 1e-6
    return maxdiff


def summarize(ev):
    err = verify(ev)
    x = ev['margin']
    # For world 0 the desired signs are + and -, for world 1 the reverse.
    # Check all four cells explicitly; never average before thresholding.
    pos = x[:,:,0]
    neg = x[:,:,1]
    aligned = np.stack((pos[...,0], -pos[...,1], -neg[...,0], neg[...,1]), -1)
    old = np.all(aligned > 1e-6, axis=-1)
    rev = np.all(aligned < -1e-6, axis=-1)
    assert old.shape == rev.shape == (5,3,2,3,9,2,2,8)
    assert not (old & rev).any()
    reference = old[:,:,:,0,0,0]
    report = dict(max_margin_error=err, max_batch_errors=ev['batch'].max(axis=(0,1,2,3,4,5)).tolist())
    correct = ev['fact_choice'] == ev['truth'][:,:,None,:,None,None,:]
    assert correct.shape == (5,3,2,2,3,9,40)
    for p, path in enumerate(PATHS):
        report[path] = branch = {}
        for i, n in enumerate(STEPS):
            baseline = ev['fact_choice'][:,:,:,:,p,0]
            current = ev['fact_choice'][:,:,:,:,p,i]
            hits = correct[:,:,:,:,p,i]
            gate = ev['fact_gate'][:,:,:,:,p,i]
            step = branch[str(n)] = dict(facts=dict(
                B_both=float(hits.all(3).mean()),
                B_both_accepted=float((hits & gate).all(3).mean()),
                B_changed=float((current != baseline).mean()),
                C_diff_between_methods=float(ev['fact_between'][:,:,:,:,p,i].mean() / (40*256))))
            for h, method in enumerate(METHODS):
                step[method] = row = dict(fact_C_changed=float(
                    ev['fact_change'][:,:,:,:,p,i,h].mean() / (40*256)))
                for j, kind in enumerate(('explicit','implicit')):
                    start = reference[:,:,:,j]
                    keep = old[:,:,:,p,i,h,j]
                    swap = rev[:,:,:,p,i,h,j]
                    assert start.size == 240
                    lost = start & ~keep & ~swap
                    row[kind] = dict(initial=int(start.sum()), original=int(keep.sum()),
                        reversed=int(swap.sum()), retained=int((start & keep).sum()),
                        converted=int((start & swap).sum()), neither=int(lost.sum()),
                        newly_original=int((~start & keep).sum()), other_reversed=int((~start & swap).sum()),
                        retained_by_seed=(start & keep).sum((1,2,3)).tolist(),
                        converted_by_seed=(start & swap).sum((1,2,3)).tolist(),
                        continuous_original=int((start & old[:,:,:,p,:i+1,h,j].all(3)).sum()))
                    assert sum(row[kind][k] for k in ('retained','converted','neither')) == row[kind]['initial']
            for j, kind in enumerate(('explicit','implicit')):
                at_start = reference[:,:,:,j]
                for status, evidence in [('retained',old),('converted',rev)]:
                    a,b = [at_start & evidence[:,:,:,p,i,h,j] for h in (0,1)]
                    step.setdefault('paired',{}).setdefault(kind,{})[status] = dict(
                        both=int((a&b).sum()), cumulative_only=int((a & ~b).sum()),
                        decay_only=int((b & ~a).sum()), neither=int((at_start & ~a & ~b).sum()))
    report['recovery'] = {}
    for j, kind in enumerate(('explicit','implicit')):
        start = reference[:,:,:,j]
        report['recovery'][kind] = rows = {}
        for h, method in enumerate(METHODS):
            eight = old[:,:,:,2,STEPS.index(8),h,j]
            final = old[:,:,:,2,-1,h,j]
            lost = start & ~eight
            stable = old[:,:,:,0,-1,h,j]
            rows[method] = dict(missing_at8=int(lost.sum()), restored_at64=int((lost & final).sum()),
                                still_original_at_both=int((start & eight & final).sum()),
                                same_only_at64=int((start & stable & ~final).sum()),
                                pulse_only_at64=int((start & ~stable & final).sum()))
    return report


def run(out, compare):
    with np.load(out/'evidence.npz', allow_pickle=False) as f:
        ev = dict(f)
    if compare:
        with np.load(compare/'evidence.npz', allow_pickle=False) as other:
            assert set(other.files) == set(ev)
            for name in ev:
                assert np.array_equal(other[name], ev[name]), name
    r = summarize(ev)
    save(out/'scores.json', r)
    print('Explicitly cued groups: retained / converted / neither')
    for p in PATHS:
        for n in STEPS:
            row = r[p][str(n)]
            print(p,n,*['%d/%d/%d' % tuple(row[m]['explicit'][k] for k in
                   ('retained','converted','neither')) for m in METHODS])
    print('All original stream checkpoints and four-way decisions verified.')


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    run(args.out, args.compare)
