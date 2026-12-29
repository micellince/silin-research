"""Check the point of intervention, baseline, boundaries, and frozen four-way scores."""
import argparse
from pathlib import Path
from lag35 import (HERE, MODES, CASES, TAGS, SEEDS, TARGET, np, t, design,
                   build, checkpoint, restore, Bank, encoded, OPEN, FILL_Q, FILL_A, cues)
from mixed35 import measures, TRAIN as OLD_TRAIN, CASES as OLD_CASES, FOLDER, save


def validate_model(z):
    """Explicitly check which ternary cells are used and when state changes."""
    for tag in ('fine_last', 'fine_split', 'fine_pool'):
        net = build(tag, SEEDS[0])
        q = z[TARGET[:3]].expand(4, -1, -1)
        assert not net.predict(q).key[..., 512:].any()
        old = t.zeros(4, 1, 256)
        for x, y in [(OPEN, int(cues(0, 0)[0])), (FILL_Q, FILL_A), (OPEN, int(cues(0, 0)[1]))]:
            x, y = z[x].expand(4, 1, -1), z[y].expand(4, 1, -1)
            base = checkpoint(net)
            future = net.predict(x)
            assert t.equal(net.m, base[1]) and t.equal(net.trace, base[2])
            fresh = net.c.content(y)
            result = net.observe(x, y, learn=False)
            assert t.equal(result['forecast'], future.A)
            assert t.equal(net.trace[:, :1].float(), fresh)
            if net.source != 'last':
                assert t.equal(net.trace[:, 1:].float(), old)
            perm = net.c.context_source[512:]
            if net.source == 'last':
                context = net.c.expand(fresh)[..., perm]
            elif net.source == 'split':
                context = t.cat((net.c.expand(fresh)[..., perm[:256]],
                                 net.c.expand(old)[..., perm[256:]]), -1)
            else:
                context = net.c.expand(fresh+old)[..., perm]
            key = net.predict(q).key
            assert t.equal(key[..., :512], q[..., :512]*q[..., net.c.mate[:512]])
            assert t.equal(key[..., 512:], q[..., 512:]*context)
            assert not net.predict(q, cold=True).key[..., 512:].any()
            old = fresh
        branch = net.clone()
        before = checkpoint(net)
        branch.observe(x, y, learn=False)
        assert net.turn == before[0] and t.equal(net.trace, before[2]) and t.equal(net.m, before[1])
        restore(branch, before)
        assert t.equal(net.predict(q).A, branch.predict(q).A)


def independently_score(ix, accept):
    # Avoid reshaping truth and conditional masks together with the main scorer.
    scores = {label: [] for label in ('stable', 'switch')}
    for seed_idx, seed in enumerate(SEEDS):
        _, mask, truth, _ = design(seed)
        per_seed = {label: [] for label in scores}
        for part in (0, 1):
            for j in range(40):
                label = 'switch' if mask[part, j//2] else 'stable'
                hit = ix[seed_idx, part, :, :, j] == truth[part, :, :, j]
                gated = hit & accept[seed_idx, part, :, :, j]
                per_seed[label].append([hit.all(), gated.all(), hit.mean()])
        for label in scores:
            assert len(per_seed[label]) == 40
            scores[label].append(np.mean(per_seed[label], axis=0))
    return {label: np.stack(vals) for label, vals in scores.items()}


def evaluate(tag, ev):
    assert tuple(ev['seeds']) == SEEDS and tuple(ev['modes']) == MODES
    assert tuple(ev['cases']) == tuple(CASES)
    assert ev['ix'].shape == (2, 5, len(CASES), 2, 2, 2, 40)
    assert ev['change'].shape == (2, 5, len(CASES), 2, 2, 40, 2)
    assert (ev['ix'] >= -1).all() and (ev['ix'] < 60).all()
    assert np.array_equal(ev['ix'] < 0, ev['margin'] <= 1e-6)
    assert np.array_equal(ev['accept'], (ev['top'] >= .32) & (ev['margin'] >= .08))
    assert np.isfinite(ev['top']).all() and np.isfinite(ev['margin']).all()
    if tag.endswith('_half'):
        with np.load(FOLDER/(tag+'.npz'), allow_pickle=False) as original:
            for k in ('ix', 'accept', 'change', 'top'):
                trusted = original[k][OLD_TRAIN.index('continuous'), :, OLD_CASES.index('end')]
                assert np.array_equal(trusted, ev[k][0, :, 0]), ('main baseline', tag, k)
    report = {}
    for i, mode in enumerate(MODES):
        report[mode] = block = {}
        for j, (case, (gap, _, _, cold)) in enumerate(CASES.items()):
            ix, accept, changes = (ev[k][i, :, j] for k in ('ix', 'accept', 'change'))
            row = measures(ix, accept, changes)
            for label, fields in independently_score(ix, accept).items():
                for score, val in zip(('four', 'gated', 'single'), fields.mean(0)):
                    assert abs(row[label][score] - val) < 1e-12
                row[label]['four_by_seed'] = fields[:, 0].tolist()
            no_context = (tag.endswith('_last') and gap >= 1) or (
                tag.endswith(('_split', '_pool')) and gap >= 2)
            if cold or no_context:
                assert row['switch']['four'] == row['switch']['B'] == 0.
                hashes = ev['pred_hash'][i, :, j]
                assert np.array_equal(hashes[:, 0, 1], hashes[:, 1, 1])
                assert np.array_equal(ix[:, :, :, 0], ix[:, :, :, 1])
                if cold:
                    assert not changes.any()
            block[case] = row
    return report


def main(out, compare):
    validate_model(encoded(Bank())[SEEDS[0]])
    reports = {}
    baseline = None
    print('Tag | direct | +gap | trained gap | trained gap, no interruption | cue casual | question casual | gap cue casual | gap question casual')
    for tag in TAGS:
        path = out / (tag+'.npz')
        with np.load(path, allow_pickle=False) as f:
            ev = dict(f)
        if compare:
            with np.load(compare/path.name, allow_pickle=False) as ref:
                assert set(ref.files) == set(ev)
                for k in ev:
                    assert np.array_equal(ev[k], ref[k]), (tag, k)
        m, d = ev['m_hash'], ev['weights_hash'][:, :, 1]
        if baseline is None:
            baseline = m, d
        assert np.array_equal(m, baseline[0]) and np.array_equal(d, baseline[1])
        reports[tag] = r = evaluate(tag, ev)
        a, b = [r[mode] for mode in MODES]
        display = (a['end'], a['gap_end'], b['gap_end'], b['end'], a['cue_casual'],
                   a['q_casual'], b['gap_cue_casual'], b['gap_q_casual'])
        print(tag, *['%g/%g' % tuple(round(100*x[k]['four'], 2) for k in ('stable','switch'))
                     for x in display], flush=True)
    save(out/'metrics.json', reports)
    print('Checked 8 models, 2 continuous streams, 5 seeds, 4 histories, 14 tests and both cue branches.')


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=HERE)
    p.add_argument('--compare', type=Path)
    args = p.parse_args()
    main(args.out, args.compare)
