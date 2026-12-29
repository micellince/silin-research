"""Replay one fold, then inspect paired predictions without adding events.

Pass --scene 1..16 to pick a held-out topic. The first eight contain explicit
timing cues. Predictions for all 32 independent probes are made from exactly
the same instant. The matrix displayed by the viewer simply wraps indices.
"""
import argparse
import json
from pathlib import Path
from continuing35 import Continuing
from joint35 import material, SEEDS, OUT, normalize, t, np
from corpus35 import ROOT


def trits(v):
    if not ((v == -1) | (v == 0) | (v == 1)).all():
        raise ValueError('Not a ternary signal')
    return ''.join('-0+'[int(x)+1] for x in v)


def compare(signal, anchors):
    """Post-hoc readout only. Action text does not enter the prediction."""
    sim = (normalize(signal) @ anchors.T).reshape(-1, 4, 2)
    return (sim[..., 0] - sim[..., 1]).mean(-1)


def build(seed=71, fold=0, fact=0, save_dir=None):
    rows = []
    for name in ('transfer_cues', 'implicit_cues'):
        rows.append(json.loads((ROOT/name/'cues.json').read_text()))
    code, streams, ask, held, _, _ = material(seed, fold)
    scenes = []
    for i in range(16):
        kind = int(i >= 8)
        index = (ask[2*i] - (352 if kind else 280)) // 2
        theme, tight, calm = rows[kind][index]
        scenes.append(dict(title=theme, kind=kind, questions=[tight, calm], views=[]))
    if save_dir is not None:
        save_dir.mkdir(exist_ok=False, parents=True)
    z = code[ask]
    for h in range(2):
        # The name A/B of the two *people* is purely an experimental convenience.
        # Neither a person ID nor a topic index is passed to the network.
        net = Continuing(seed)
        log = [(code[x], code[y]) for x, y in streams['interleaved'][h*2+fact]]
        for q, answer in log:
            net.commit(q, answer)
        before = net.forecast(z)
        assert net.sleep(log) and net.turn == 92
        after = net.forecast(z)
        assert all(t.equal(x, y) for x, y in zip(before[:2], after[:2]))
        # These templates were excluded from each subject's learning stream.
        ref = normalize(net.person.reply_codes(code[held]))
        scores = t.stack([compare(x, ref) for x in
                          (before.contribution, before.displacement, after.displacement)])
        # Verify the UI data against both archived experiments, for every topic.
        with np.load(OUT/'sleep/evidence.npz') as ev:
            old = ev['margin'][SEEDS.index(seed), fold, 3, h, fact, :2].reshape(2, -1)
            assert np.allclose(old, scores[1:].numpy(), rtol=0, atol=1.e-6)
        with np.load(OUT/'joint/evidence.npz') as ev:
            old = ev['address'][SEEDS.index(seed), fold, 4, h, fact].reshape(-1)
            assert np.allclose(old, scores[0].numpy(), rtol=0, atol=1.e-6)
        if save_dir is not None:
            path = save_dir/('subject-%d.npz' % (h+1))
            net.save(path)
            restored = Continuing.load(path)
            assert all(t.equal(x, y) for x, y in zip(restored.forecast(z), after))
        for i in range(32):
            j = i//2
            a, b, c = (trits(v[i]) for v in before)
            d = trits(after.displacement[i])
            scenes[j]['views'].append(dict(a=a, b=b, c=c, d=d,
                changed=sum(x != y for x, y in zip(c, d)),
                values=[round(float(v), 8) for v in scores[:, i]]))
    return dict(seed=seed, fold=fold, fact=fact, scenes=scenes)


def describe(scene):
    names = ('甲·紧', '甲·宽', '乙·紧', '乙·宽')
    result = dict(主题=scene['title'], 情境=scene['questions'])
    # Unit of values is a signed difference in mean cosine, not probability.
    for name, row in zip(names, scene['views']):
        b, c, d = row['values']
        result[name] = dict(内容B=b, 整理前C=c, 整理后C=d, C变化格数=row['changed'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=71)
    parser.add_argument('--fold', type=int, choices=range(3), default=0)
    parser.add_argument('--fact', type=int, choices=(0,1), default=0)
    parser.add_argument('--scene', type=int, choices=range(1,17), default=4)
    parser.add_argument('--save-dir', type=Path, help='New directory for the two numerical states')
    parser.add_argument('--export', type=Path, help='New JSON file for a local viewer')
    args = parser.parse_args()
    result = build(args.seed, args.fold, args.fact, args.save_dir)
    print('正值靠近自己试，负值靠近请教。以下均为相似度差。')
    print(json.dumps(describe(result['scenes'][args.scene-1]), ensure_ascii=False, indent=2))
    if args.export:
        with args.export.open('x', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, separators=(',',':'))
