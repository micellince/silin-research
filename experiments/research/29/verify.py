"""Recheck the archived predictions, forward alphabet, state dynamics and baseline."""
from evaluate import (MODELS,DEST,OUT,RUNS,HERE,Trial,tri,t,np,json,digest,extra_messages,
                      run,bottleneck,data,doubled)
from fold import fold, MODES


def check():
    fit = json.loads((DEST/'fit.json').read_text())
    report = json.loads((DEST/'report.json').read_text())
    for path in [HERE/'model.py', HERE/'PLAN.md', OUT/'encoded.npz',
                 *(OUT.parent/f for f in ('lab.py','network.py','score.py','corpus.py','probes.py'))]:
        assert digest(path)==fit['source'][path.name],path
    assert digest(HERE/'probe_inputs.npz')==report['probe_sha']
    scores = np.load(DEST/'scores.npz')
    d = data('tile')
    assert report['geometry']==bottleneck(d)
    ref = t.load(OUT/'models'/'F.pt',weights_only=True,map_location='cpu')
    new = t.load(MODELS/'tile_F73.pt',weights_only=True,map_location='cpu')
    assert all(t.equal(v,new[k]) for k,v in ref.items())
    assert np.array_equal(scores['tile_F73'],np.load(OUT/'scores.npz')['F'])
    extra = extra_messages()
    saved = json.loads((DEST/'reversals.json').read_text())
    # Check equivalence of the two readouts before untied learning.
    for mode in ('F73','F50','T50'):
        tile,direct = Trial('tile',mode),Trial('direct',mode)
        a = doubled(d.code[:,:8]).flatten(1,2)
        h1,c1,p1 = tile.roll(a)
        h2,c2,p2 = direct.roll(a)
        assert t.equal(h1,h2) and t.equal(c1,c2)
        assert t.allclose(p1,p2,atol=1e-6)
        clone = a[:,:,tile.up].reshape(*a.shape[:2],6,2,6,2).mean((3,5))
        assert t.equal(clone.flatten(2),a)
    for grid,mode in RUNS:
        key = grid+'_'+mode
        net = Trial(grid,mode)
        net.load_state_dict(t.load(MODELS/(key+'.pt'),map_location='cpu',weights_only=True))
        assert all(p.dtype==t.float32 and t.isfinite(p).all() for p in net.parameters())
        q = data(grid)
        # The internal messages and all retrieved keys have only three values,
        # even with gradients enabled. Only continuous baselines may carry
        # fractional values to the next message.
        h = t.zeros(len(net.w),net.n)
        for x in doubled(q.code[:,:6]).flatten(1,2).unbind(1):
            trace = []
            h,features,state = net.advance(h,x,trace)
            assert len(trace)==3 and all(t.equal(v,tri(v)) for v in trace)
            if not mode.startswith('F'):
                assert t.equal(h,tri(h))
            h = h.detach()
        with t.inference_mode():
            row,mat,probes = run(net.eval(),q,extra)
            assert row==report['runs'][key]
            assert np.array_equal(mat,scores[key])
            assert probes==saved[key]
    assert json.loads((DEST/'fold.json').read_text())=={m:fold(m) for m in MODES}
    print('Verified',len(RUNS),'runs, 28/F exact weights and scores, forward alphabets, control mappings and recency probes.')


if __name__=='__main__':
    check()
