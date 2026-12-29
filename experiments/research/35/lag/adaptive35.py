"""Post hoc test. Two observed codes plus an optional prediction-error bit per code."""
from lag35 import (HERE, MODES, CASES, SEEDS, TARGET, Bank, encoded, design,
                   Lag, Regularized, build, train, probe, normalize, digest_tensor,
                   np, t, save_ev, Path, argparse, monotonic)

OUT = HERE / 'adaptive'
ALLMODES = (*MODES, 'varied')
TAGS = ('fine_familiar', 'fine_auto', 'fine_half', 'fine_last', 'fine_split', 'fine_pool')
FIRST = np.arange(0, 60, 6)
LAST = FIRST + 5
assert len(set(FIRST) | set(LAST) | set(TARGET)) == 60
EXTRA = {f'{kind}{j}': (int(uid), 220+int(uid))
         for kind, group in [('varied', FIRST), ('unseen', LAST)] for j, uid in enumerate(group)}
ALLCASES = (*CASES, *EXTRA)


class Adaptive(Lag):
    def __init__(self, circuit, batch, ridge, source):
        super().__init__(circuit, batch, ridge, 'split')
        assert source in ('familiar', 'auto')
        self.source = source
        # Last column is the predictability flag (always false in the ablation).
        self.trace = t.zeros(batch, 2, 257, dtype=t.int8)

    def source_index(self):
        content = self.trace[:, :, :256].float()
        u = normalize(content)
        leverage = ((u @ self.decoder) * u).sum(-1)
        predictable = self.trace[:, :, 256].float()
        empty = (content.abs().sum(-1) == 0)
        # Empty slots lose; then prefer informative, familiar codes. A tie
        # consistently chooses the most recent actual reply.
        cost = leverage + 2*predictable + 4*empty
        return cost.argmin(-1)

    def context(self):
        chosen = self.trace[t.arange(self.batch), self.source_index(), :256]
        return self.c.expand(chosen[:, None].float())

    @t.no_grad()
    def observe(self, x, y, *, learn=True):
        result = Regularized.observe(self, x, y, learn=learn)
        r = self.c.content(y)
        predictable = result['surprise'] <= r.square().mean(-1) / 16
        if self.source == 'familiar':
            predictable.zero_()
        slot = t.cat((r.to(t.int8), predictable[:, :, None].to(t.int8)), -1)
        self.trace = t.cat((slot, self.trace[:, :1]), 1)
        return result

    def clone(self):
        out = Adaptive(self.c, self.batch, self.ridge, self.source)
        out.turn = self.turn
        for k in ('m', 'trace', 'P', 'weights', 'decoder'):
            setattr(out, k, getattr(self, k).clone())
        return out


def varied(seed):
    ids = np.random.default_rng(seed+35889).permutation(FIRST.repeat(8))
    assert np.array_equal(np.unique(ids, return_counts=True)[1], [8]*10)
    return np.stack((ids, ids+220), 1)


def make_net(tag, seed):
    if tag in TAGS[:2]:
        base = build('fine_half', seed)
        return Adaptive(base.c, base.batch, base.ridge, tag.split('_')[1])
    return build(tag, seed)


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    reference = {}
    bank = encoded(Bank())
    start = monotonic()
    for tag in TAGS:
        records = []
        for mode in ALLMODES:
            for seed in SEEDS:
                fillers = varied(seed) if mode == 'varied' else None
                training = 'continuous_gap' if mode == 'varied' else mode
                net, mh = train(tag, seed, bank[seed], training, net=make_net(tag, seed), fillers=fillers)
                expected = (mh, digest_tensor(net.decoder))
                assert reference.setdefault((mode, seed), expected) == expected
                perm = design(seed)[-1]
                ev = probe(net, bank[seed], perm, extra=EXTRA)
                if seed == SEEDS[0]:
                    alt = probe(net, bank[seed], perm, reverse=True, extra=EXTRA)
                    assert all(np.array_equal(ev[k], alt[k]) for k in alt)
                ev['m_hash'] = np.asarray(mh, dtype='S64')
                records.append(ev)
        traces = {k: np.stack([r[k] for r in records]).reshape(3, 5, *records[0][k].shape)
                  for k in records[0]}
        traces.update(cases=np.array(ALLCASES), modes=np.array(ALLMODES), seeds=np.array(SEEDS))
        save_ev(out, tag, traces)
        print(tag, round(monotonic()-start,1), 's', flush=True)


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=OUT)
    run(p.parse_args().out)
