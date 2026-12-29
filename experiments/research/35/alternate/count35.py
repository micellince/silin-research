"""Single-pass, integer correlation memory for Silin 35. No retrieval index."""
from pathlib import Path
import argparse
import math
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from corpus35 import Bank, SEEDS, histories, np, pack, t, tri
from network35 import Circuit, Spec

TAGS = ('count81', 'blind81', 'count1024', 'pair1024', 'wide1024')
TAGS += ('widepair1024', 'pair_fixed1024', 'count_low1024')
PAIRED = {'pair1024', 'pair_fixed1024', 'widepair1024'}
LOW = {'pair1024', 'count_low1024', 'widepair1024'}
WIDTH = 256


def threshold(n, k, low):
    density = 4/9 if low else 2/3
    return .42 * math.sqrt(n * k * density**2 * 2/3)


class Counter:
    """One table per independent history. The only persistent learned state is C and n."""
    def __init__(self, worlds, k, low=False):
        self.C = t.zeros(worlds, k, WIDTH, dtype=t.int8)
        self.n = 0
        self.low = low

    def observe(self, x, y):
        b, k, d = self.C.shape
        assert x.shape == (b, k) and y.shape == (b, d)
        assert x.dtype == y.dtype == t.int8
        if self.n >= 127:
            raise OverflowError('Widen the signed counters before continuing')
        self.C.add_(x[:, :, None] * y[:, None, :])
        self.n += 1

    def predict(self, q):
        b, k, _ = self.C.shape
        assert q.ndim == 2 and q.size(1) == k and q.dtype == t.int8
        # Float32 speeds up exact small integer dot products on CPU.
        # Maximum possible absolute partial sum is 127 * 1024 < 2**24.
        z = t.bmm(q.float().expand(b, -1, -1), self.C.float())
        return tri(z, threshold(self.n, k, self.low)).to(t.int8)


def decode(a, contents):
    """No candidate data travels upstream. Compare reply codes only."""
    x, y = a.float(), contents.float()
    norm_x = x.square().sum(-1, keepdim=True).clamp_min(1)
    norm_y = y.square().sum(-1).clamp_min(1)
    return (x @ y.T) / (norm_x * norm_y).sqrt()


def features(bank, seed, tag):
    if tag not in TAGS:
        raise ValueError(tag)
    wide = tag in ('wide1024', 'widepair1024')
    circuit = Circuit(Spec(wide=wide), seed)
    codes = bank.project(seed, 1024, wide=wide)
    if tag in ('count81', 'blind81'):
        keys = bank.narrow[:220]
    else:
        keys = codes[:220]
    if tag in PAIRED:
        cycle = np.random.default_rng(35481 + seed).permutation(1024)
        mate = np.empty_like(cycle)
        mate[cycle] = np.roll(cycle, 1)
        assert np.all(mate != np.arange(1024))
        keys = keys * keys[:, mate]
    keys = keys.to(t.int8)
    probes = keys
    if tag == 'blind81':
        rng = np.random.default_rng(35482 + seed)
        probes = t.from_numpy(rng.integers(-1, 2, size=(1, 81), dtype=np.int8))
    return keys[:60], probes, codes[220:], circuit


@t.no_grad()
def simulate(bank, seed, tag):
    keys, probes, replies, circuit = features(bank, seed, tag)
    streams, _ = histories(seed)
    model = Counter(len(streams), keys.shape[1], tag in LOW)
    for turn in range(streams.shape[1]):
        j, r = streams[:, turn, :].T
        # The runner supplies observed content one turn at a time.
        model.observe(keys[j], circuit.content(replies[r]).to(t.int8))
    a = model.predict(probes)
    if tag == 'blind81':
        a = a.expand(-1, 220, -1)
    assert a.shape == (61, 220, WIDTH)
    # The shuffled candidate bank is constructed only after all predictions.
    perm = np.random.default_rng(35219 + seed).permutation(60)
    shuffled = circuit.content(replies[perm]).to(t.int8)
    scores = decode(a, shuffled)[:, :, np.argsort(perm)]
    # Exact commutativity under full-turn reorderings.
    for z in (a, scores):
        assert (z[0:1] == z[21:41]).all()
        assert t.equal(z[1:21], z[41:61])
    return pack(a.numpy()), scores.numpy()


def generate(bank, tag, out):
    from time import monotonic
    start = monotonic()
    packed, scores = zip(*(simulate(bank, seed, tag) for seed in SEEDS))
    # Adjacent worlds compress well in column-major storage. Axes are unchanged.
    trace = dict(A=np.asfortranarray(np.stack(packed, axis=1)),
                 scores=np.asfortranarray(np.stack(scores)),
                 width=np.array(WIDTH), seeds=np.array(SEEDS))
    assert trace['A'].shape == (2, 5, 61, 220, 32)
    assert trace['scores'].shape == (5, 61, 220, 60)
    assert trace['scores'].dtype == np.float32
    assert np.isfinite(trace['scores']).all()
    dest = out / (tag + '.npz')
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            assert set(z.files) == set(trace)
            for k, value in trace.items():
                assert np.array_equal(z[k], value), (tag, k)
        mode = 'identical'
    else:
        tmp = dest.with_suffix('.part')
        with tmp.open('xb') as f:
            np.savez_compressed(f, **trace)
        tmp.rename(dest)
        mode = 'saved'
    print(tag, mode, dest.stat().st_size, 'bytes', round(monotonic()-start, 2), 's', flush=True)


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    bank = Bank()
    for tag in TAGS:
        generate(bank, tag, out)
