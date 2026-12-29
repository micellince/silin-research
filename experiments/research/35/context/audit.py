"""NumPy-only verification and rescoring of stored context traces."""
from pathlib import Path
import argparse, csv, hashlib, json, os, sys
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
ROOT = Path(__file__).resolve().parent


def labels(folder):
    with np.load(folder/'fixture.npz') as f:
        assert list(f['seeds']) == [19,71,233,509,997]
        assert (np.sort(f['perm'],axis=1) == np.arange(60)).all()
        assert all(np.unique(x,axis=0).shape[0]==12 for x in f['cue_codes'])
        queries = np.array([q for q in range(60) if q%6 in (1,3)])
        assert np.array_equal(queries, f['ask'])
        rows, probes = f['rows'], list(f['probes'])
    # Every answer comes from an actual episode, indexed here only after recording.
    gold = np.full((5,2,2,2,20),-1)
    last = np.full((5,2,2,1,20),-1)
    for s,o,w in np.ndindex(5,2,2):
        records = rows[s,o,w]
        for half in np.split(records,2):
            assert np.array_equal(np.sort(half[:,0]),queries)
            assert half[:,1].sum()==10
        for q,c,r in records:
            j = np.where(q==queries)[0].item()
            assert c in (0,1) and r in (q,q+1) and gold[s,o,w,c,j]==-1
            gold[s,o,w,c,j] = last[s,o,w,0,j] = r
    assert (gold>=0).all() and (gold[:,:,:,0,:]==queries).sum()==200
    assert np.array_equal(rows[:,:,:, :,0],np.broadcast_to(rows[:,:1,:1,:,0],(5,2,2,40)))
    assert np.array_equal(rows[:,:,0,:,:2],rows[:,:,1,:,:2])
    assert (rows[:,0,:,:,1]+rows[:,1,:,:,1]==1).all()
    assert np.array_equal(gold[:,0],gold[:,1])
    assert np.array_equal(gold[:,:,0],gold[:,:,1,::-1])
    assert (gold[:,:,:,0] != gold[:,:,:,1]).all()
    assert (last[:,0]!=last[:,1]).all()
    return gold,last,probes


def measure(scores, gold, last, delta):
    # Axes of scores: seed, chronology, association, cue, question, candidate.
    assert scores.shape == (*gold.shape,60) and np.isfinite(scores).all()
    sorted_scores = np.sort(scores,axis=-1)
    top = sorted_scores[...,-1]
    gap = top-sorted_scores[...,-2]
    winner = np.where(gap>1e-6, scores.argmax(-1), -1)
    ok = winner == gold
    quartet = ok.all((2,3))
    first = np.take_along_axis(scores,gold[...,None],axis=-1)[...,0]
    other = np.take_along_axis(scores,gold[:,:,:,::-1,:,None],axis=-1)[...,0]
    out = dict(single=ok.mean(), quartet=quartet.mean(), eight=quartet.all(1).mean(),
               pair_only=(first-other>1e-6).all((2,3)).mean(),
               last_answer=(winner==last).mean(), cue_switch=(winner[:,:,:,0]!=winner[:,:,:,1]).mean(),
               gain=(first-other).mean())
    if delta is not None:
        out.update(committed_four=(ok & (top>=.32) & (gap>=.08)).all((2,3)).mean(),
                   a_change=delta[...,0].mean()/1024, b_change=delta[...,1].mean()/256)
    out.update({f'seed_{s}':v for s,v in zip([19,71,233,509,997],quartet.mean((1,2)))})
    return {k:round(float(v),9) for k,v in out.items()}


def audit(folder):
    gold,last,probes = labels(folder)
    for tag in ('dual','pair','half','all_ctx','untrained','dual_empty','first','last'):
        with np.load(folder/(tag+'.npz')) as z:
            for train in (['empty'] if tag=='dual_empty' else ['direct','gap']):
                raw = z[train]
                delta = z[train+'_delta'] if train+'_delta' in z else None
                assert np.array_equal(raw[:,:,probes.index('cold')],raw[:,:,probes.index('empty')])
                if tag=='untrained': assert not raw.any()
                for j,contrast in enumerate(('color','spoken')):
                    for k,test in enumerate(probes):
                        scores = raw[:,j,k]
                        d = None if delta is None else delta[:,j,k]
                        if test in ('cold','empty') or tag in ('pair','dual_empty','untrained') or (
                            tag=='last' and test.startswith('gap_')):
                            assert np.array_equal(scores[:,:,:,0],scores[:,:,:,1])
                        out = measure(scores,gold,last,d)
                        if test=='blind':
                            assert (scores == scores[...,:1,:]).all() and out['quartet']<=.05
                        if tag=='first' and test not in ('cold','empty','blind'): assert out['quartet']==1
                        yield dict(network=tag,contrast=contrast,training=train,test=test,**out)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path,nargs='?',default=ROOT/'evidence')
    cli.add_argument('--source',action='store_true')
    a=cli.parse_args()
    if a.source:
        with np.load(a.folder/'sources.npz') as z:
            for name,digest in json.loads(z['sha256'].item()).items():
                assert hashlib.sha256((ROOT.parents[1]/name).read_bytes()).hexdigest()==digest,name
    records=list(audit(a.folder))
    writer=csv.DictWriter(sys.stdout,fieldnames=records[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
