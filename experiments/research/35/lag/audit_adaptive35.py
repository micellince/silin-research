"""Audit controls, branch isolation diagnostics, and all secondary comparisons."""
from adaptive35 import (ALLMODES, ALLCASES, EXTRA, TAGS, SEEDS, CASES, OUT,
                        Bank, encoded, make_net, t, np, argparse, Path, HERE, varied)
from lag35 import OPEN, FILL_Q, FILL_A, cues, checkpoint
from mixed35 import measures, save


def inputs_check(z):
    for tag in TAGS[:2]:
        net = make_net(tag, SEEDS[0])
        for x, y in [(OPEN, int(cues(0, 0)[0])), (FILL_Q, FILL_A)]*3:
            x, y = z[x].expand(4,1,-1), z[y].expand(4,1,-1)
            pre = net.predict(x)
            actual = net.c.content(y)
            flag = (pre.drive - actual).square().sum(-1) <= actual.square().sum(-1)/16
            old = checkpoint(net)[2]
            net.observe(x, y)
            assert t.equal(net.trace[:, :1, :256].float(), actual)
            assert t.equal(net.trace[:, 1:], old[:, :1])
            if tag == 'fine_auto':
                assert t.equal(net.trace[:, :1, 256].bool(), flag)
            else:
                assert not net.trace[:, :, 256].any()
            chosen = []
            for i in range(4):
                costs = []
                for j in (0,1):
                    item = net.trace[i, j, :256].double()
                    cost = float((item @ net.decoder[i].double() @ item) / item.square().sum()) if item.any() else 0.
                    costs.append((not bool(item.any()), int(net.trace[i, j, 256]), cost, j))
                chosen.append(min(costs)[-1])
            assert chosen == net.source_index().tolist()
            assert t.equal(net.context(), net.c.expand(net.trace[t.arange(4), chosen, :256].float()[:,None]))
    for seed in SEEDS:
        assert len(set(varied(seed)[:, 0]).intersection([x for n,(x,y) in EXTRA.items() if n.startswith('unseen')])) == 0


def check(tag, ev, parent):
    assert tuple(ev['modes']) == ALLMODES and tuple(ev['cases']) == ALLCASES
    assert tuple(ev['seeds']) == SEEDS
    assert ev['ix'].shape == (3, 5, 34, 2, 2, 2, 40)
    assert np.array_equal(ev['ix'] < 0, ev['margin'] <= 1e-6)
    assert np.array_equal(ev['accept'], (ev['top'] >= .32) & (ev['margin'] >= .08))
    if tag in TAGS[2:]:
        with np.load(parent/(tag+'.npz'), allow_pickle=False) as z:
            for name in ('ix','top','margin','change','accept','pred_hash'):
                assert np.array_equal(z[name], ev[name][:2,:,:len(CASES)]), (tag,name)
            for name in ('m_hash', 'weights_hash'):
                assert np.array_equal(z[name], ev[name][:2]), (tag,name)
        assert (ev['selected'] == -1).all()
    else:
        assert np.isin(ev['selected'], [0, 1]).all()
    results = {}
    for i, mode in enumerate(ALLMODES):
        results[mode] = block = {}
        for j, case in enumerate(ALLCASES):
            ix, accept, changes = (ev[k][i, :, j] for k in ('ix','accept','change'))
            r = measures(ix, accept, changes)
            if case == 'cold' or (case == 'two_gaps' and tag != 'fine_half'):
                assert not r['switch']['four'] and not r['switch']['B']
            if tag in TAGS[:2] and case not in ('cold','two_gaps'):
                cue_slot = 1 if case.startswith('gap_') or case in EXTRA else 0
                r['cue_selected'] = float((ev['selected'][i, :, j] == cue_slot).mean())
            block[case] = r
        for kind in ('varied','unseen'):
            rows = [block[f'{kind}{j}'] for j in range(10)]
            mixed = {label: {name: float(np.mean([r[label][name] for r in rows]))
                             for name in rows[0][label]} for label in ('stable','switch')}
            mixed['switch_range'] = [func(r['switch']['four'] for r in rows) for func in (min,max)]
            if tag in TAGS[:2]:
                mixed['cue_selected'] = float(np.mean([r['cue_selected'] for r in rows]))
            block[kind+'_mean'] = mixed
    return results


def main(out, parent, compare):
    inputs_check(encoded(Bank())[SEEDS[0]])
    reference = None
    reports = {}
    print('model | training | direct | fixed filler | ten varied fillers | ten unseen fillers | cue casual | q casual')
    for tag in TAGS:
        with np.load(out/(tag+'.npz'), allow_pickle=False) as z:
            ev = dict(z)
        if compare is not None:
            with np.load(compare/(tag+'.npz'), allow_pickle=False) as ref:
                assert set(ev) == set(ref.files)
                for k in ev:
                    assert np.array_equal(ev[k], ref[k]), (tag,k)
        m, d = ev['m_hash'], ev['weights_hash'][:, :, 1]
        if reference is None:
            reference = m, d
        assert np.array_equal(m, reference[0]) and np.array_equal(d, reference[1])
        reports[tag] = check(tag, ev, parent)
        for mode, row in reports[tag].items():
            items = ('end','gap_end','varied_mean','unseen_mean','cue_casual','q_casual')
            print(tag,mode,*['%g/%g' % tuple(round(100*row[k][label]['four'],2)
                                              for label in ('stable','switch')) for k in items])
    save(out/'metrics.json', reports)
    print('Verified original conditions, full m sequence hashes, D, selection mechanism, and branch boundaries.')


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--parent', type=Path, default=HERE)
    p.add_argument('--compare', type=Path)
    args = p.parse_args()
    main(args.out, args.parent, args.compare)
