"""Reconstruct the signed outputs without simulating a counter table.

Uses a query-by-history dot product and exact, integer rank-one changes.
Both complete-turn permutations and candidate order are checked separately.
"""
from pathlib import Path
import argparse
from count35 import HERE, TAGS
from corpus35 import Bank, SEEDS, IX, TARGET, histories, np, save, t, unpack
from network35 import Circuit, Spec, project
from metrics35 import line, summarize, to_evidence


def reference_codes(bank, tag, seed):
    spec = Spec(wide=tag.startswith('wide'))
    circuit = Circuit(spec, seed)
    z = project(bank.wide if spec.wide else bank.narrow, spec, seed)
    y = circuit.content(z[220:]).numpy().astype(np.int32)
    x = (bank.narrow if tag.endswith('81') else z)[:220].numpy().astype(np.int32)
    if 'pair' in tag:
        order = np.random.default_rng(seed+35481).permutation(x.shape[1])
        prod = np.empty_like(x)
        prod[:, order] = x[:, order] * np.roll(x[:, order], 1, axis=1)
        x = prod
    q = x
    if tag == 'blind81':
        q = np.random.default_rng(seed+35482).integers(-1, 2, (1, 81), dtype=np.int8)
    # Direct evaluation at n=60. Signed integer ranges are 0..15, 0..37, 0..56.
    cutoff = 15 if tag.endswith('81') else 37 if tag in (
        'pair1024', 'widepair1024', 'count_low1024') else 56
    return x[:60], q.astype(np.int32), y, cutoff


def verify_seed(bank, tag, seed, a, scores):
    x, q, y, cutoff = reference_codes(bank, tag, seed)
    streams, gold = histories(seed)
    ask, reply = streams[0].T
    similarity = q @ x[ask].T
    content = y[reply]
    base = similarity @ content
    for i in range(21):
        if i:
            j, k = IX[i-1]
            z = base + (similarity[:, j] - similarity[:, k])[:, None] * (content[k] - content[j])
        else:
            z = base
        expected = (z > cutoff).astype(np.int8) - (z < -cutoff).astype(np.int8)
        assert (a[i] == expected).all(), (tag, seed, i, 'A')
    for arr in (a, scores):
        assert (arr[0:1] == arr[21:41]).all()
        assert np.array_equal(arr[1:21], arr[41:61])
    # Evaluate all 60 replies in original order, including possible tied scores.
    av = a[:21].astype(np.float64)
    norms = np.maximum(np.linalg.norm(av, axis=-1, keepdims=True), 1)
    norms = norms * np.maximum(np.linalg.norm(y, axis=-1), 1)
    cos = (av @ y.T) / norms
    assert np.allclose(cos, scores[:21], rtol=0, atol=2e-7)
    order = np.argsort(cos, axis=-1)
    largest = np.take_along_axis(cos, order[..., -2:], axis=-1)
    choice = np.where(largest[..., 1] - largest[..., 0] > 1e-6, order[..., -1], -1)
    # Direct symbol disagreement, independent of bit packing and score helpers.
    hits, both = [], []
    for offset in (0, 60, 120):
        diffs = np.count_nonzero(a[1:21, offset+TARGET] != a[0, offset+TARGET], axis=-1)
        winners = diffs == diffs.max(axis=0)
        true_wins = [winners[j//2, j] / winners[:, j].sum() for j in range(40)]
        correct = [choice[0, offset+uid] == gold[0, uid] and
                   choice[1+j//2, offset+uid] == gold[1+j//2, uid]
                   for j, uid in enumerate(TARGET)]
        hits.append(np.mean(true_wins))
        both.append(np.mean(correct))
    return hits, both


def audit(bank, tag, out, compare):
    path = out / (tag + '.npz')
    with np.load(path, allow_pickle=False) as z:
        assert sorted(z.files) == ['A', 'scores', 'seeds', 'width']
        assert int(z['width']) == 256 and tuple(z['seeds']) == SEEDS
        bits, scores = z['A'], z['scores']
        assert bits.dtype == np.uint8 and bits.shape == (2, 5, 61, 220, 32)
        assert scores.dtype == np.float32 and scores.shape == (5, 61, 220, 60)
        if compare is not None:
            with np.load(compare / path.name, allow_pickle=False) as original:
                assert set(z.files) == set(original.files)
                for k in z.files:
                    assert np.array_equal(z[k], original[k]), (tag, k)
    results = [verify_seed(bank, tag, seed, unpack(bits[:, i], 256), scores[i])
               for i, seed in enumerate(SEEDS)]
    report = summarize(to_evidence(path))
    local, both = np.asarray(results).mean(axis=0)
    for j, name in enumerate(('original', 'near', 'casual')):
        item = report['A'][name]
        assert abs(local[j] - item['local']) < 1e-12
        assert abs(local[j] - item['reverse']) < 1e-12
        assert abs(both[j] - report['choice'][name]['default']['both']) < 1e-12
        if tag == 'blind81':
            assert abs(local[j] - .05) < 1e-12
            assert report['A']['ask'] == 0.
    line(tag, report)
    return report


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE, help='directory containing the traces')
    parser.add_argument('--compare', type=Path, help='optional second directory for exact array comparison')
    args = parser.parse_args()
    bank = Bank()
    print('tag           exact near casual reverse | self near far | B Q | both: exact near casual | spill | FP_near far')
    reports = {tag: audit(bank, tag, args.out, args.compare) for tag in TAGS}
    save(args.out/'metrics.json', reports)
    print('Verified all 8 conditions, 5 seeds, 61 histories, 220 probes and 60 scores per probe.')
