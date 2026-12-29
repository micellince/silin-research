"""NumPy batch replay and common readout metrics. No data are fitted to test questions."""
import argparse
from pathlib import Path
from online35 import HERE, KEYS, METHODS, SUPPORT_FLOOR
from corpus35 import Bank, SEEDS, TARGET, histories, np, save, t, unpack
from network35 import Circuit, Spec
from metrics35 import line, summarize, to_evidence


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15)


def reference(bank, seed, kind):
    z = bank.project(seed, 1024, wide=True)
    contents = Circuit(Spec(wide=True), seed).content(z[220:]).numpy().astype('float64')
    x = z[:220].numpy().astype('float64')
    if kind == 'x':
        return unit(x), contents
    cycle = np.random.default_rng(seed + 35481).permutation(1024)
    pair = np.empty_like(x)
    pair[:, cycle] = x[:, cycle] * np.roll(x[:, cycle], 1, axis=1)
    if kind == 'mix':
        return unit(np.hstack((unit(x[:, :512]), unit(pair[:, 512:])))), contents
    return unit(pair), contents


def check_seed(bank, seed, kind, method, a, scores, s):
    q, contents = reference(bank, seed, kind)
    streams, _ = histories(seed)
    # Archive order is original. Replay the mathematical predictor in the dual,
    # without constructing a 1024 x 256 weight table or an inverse factor.
    for i, stream in enumerate(streams):
        x, y = q[stream[:, 0]], contents[stream[:, 1]]
        g = x @ x.T
        u = q @ x.T
        if method == 'rls':
            b = np.linalg.solve(g + np.eye(60) * (3/17), np.hstack((y, u.T)))
            pred = u @ b[:, :256]
            assert np.allclose(s[i], (u * b[:, 256:].T).sum(-1), atol=1e-10, rtol=0)
        else:
            residuals = np.linalg.solve(np.eye(60) + .85 * np.tril(g, -1), y)
            pred = .85 * (u @ residuals)
        v = unit(pred) * 16
        symbols = np.sign(v) * (np.abs(v) > .42)
        assert np.array_equal(symbols, a[i]), (kind, method, seed, i)
    expected = unit(a.astype('float64')) @ unit(contents).T
    assert np.allclose(expected, scores, rtol=0, atol=2e-7)


def order_effect(bits, choice):
    # Average both association settings. Each has two complete-turn orders.
    ids = np.repeat(np.arange(20), 2)
    valid = ids[:, None] == np.arange(20)[None, :]
    rows = []
    for i in range(20):
        x = [0, 1+i]
        y = [21+i, 41+i]
        delta = bits[:, :, x] ^ bits[:, :, y]
        edits = np.unpackbits(delta[0] | delta[1], axis=-1).mean(-1)
        switched = choice[:, x] != choice[:, y]
        rows.append([edits[..., 120+TARGET], switched[..., 120+TARGET]])
    bytype = np.asarray(rows).mean(axis=(2, 3)).transpose(1, 2, 0)
    return dict(target_A=float(bytype[0][valid].mean()),
                target_choice=float(bytype[1][valid].mean()),
                other_A=float(bytype[0][~valid].mean()),
                other_choice=float(bytype[1][~valid].mean()))


def verify(path, compare, bank, kind, method):
    with np.load(path, allow_pickle=False) as z:
        assert tuple(z['seeds']) == SEEDS and int(z['width']) == 256
        bits, scores, errors = z['A'], z['scores'], z['audit']
        assert bits.shape == (2, 5, 61, 220, 32) and bits.dtype == np.uint8
        assert scores.shape == (5, 61, 220, 60) and scores.dtype == np.float32
        assert errors.shape == (5, 61, 3) and errors.max() < 1e-10
        assert ('support' in z) == (method == 'rls')
        support = z['support'] if 'support' in z else None
        if compare is not None:
            with np.load(compare/path.name, allow_pickle=False) as ref:
                assert set(ref.files) == set(z.files)
                for key in z.files:
                    assert np.array_equal(z[key], ref[key]), (path.name, key)
    for j, seed in enumerate(SEEDS):
        check_seed(bank, seed, kind, method, unpack(bits[:, j], 256), scores[j],
                   None if support is None else support[j])
    ev = to_evidence(path)
    report = summarize(ev)
    report['order'] = order_effect(bits, ev['ix'])
    report['max_abs_error'] = dict(zip(('weights', 'prediction', 'support'),
                                       errors.max(axis=(0, 1)).tolist()))
    if support is not None:
        assert max(report['order'].values()) == 0.
        assert float(np.abs(support - support[:, :1]).max()) < 1e-10
        # Only change the boolean acceptance condition, preserving forced ranks.
        gated = dict(ev, top=np.where(support >= SUPPORT_FLOOR, ev['top'], 0.))
        report['gated'] = summarize(gated)['choice']
        report['support_summary'] = {label: float(support[:, 0, cols].mean())
                                     for label, cols in [('casual', 120+TARGET),
                                                         ('unknown_near', slice(180, 200)),
                                                         ('unknown_far', slice(200, 220))]}
    line(path.stem, report)
    return report


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=HERE)
    p.add_argument('--compare', type=Path)
    a = p.parse_args()
    bank = Bank()
    reports = {}
    print('tag           exact near casual reverse | self near far | B Q | both: exact near casual | spill | FP_near far')
    for key in KEYS:
        for method in METHODS:
            name = f'{method}_{key}'
            reports[name] = verify(a.out/(name+'.npz'), a.compare, bank, key, method)
    save(a.out/'metrics.json', reports)
    print('NumPy dual replay verified all 6 conditions, 5 seeds, 61 histories, 220 probes and 60 scores per probe.')
