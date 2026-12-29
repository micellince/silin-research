"""Matched-length follow-up. The time words are equally long in this test."""
import argparse
from pathlib import Path

from review44 import material, probe, HERE, SEEDS, csv_bytes, t, read

LONG = ('conflict', 'agree', 'place')


def prompts():
    items = [s.split('\t') for s in (HERE/'topics.tsv').read_text(encoding='utf8').splitlines()]
    out = {k+'_'+side:[] for k in LONG for side in ('first', 'last')}
    out.update(tagged=[], selected=[])
    for noun, issue in items:
        times = [f'离{noun}还有十五分钟', f'离{noun}还有三个星期']
        for j in range(2):
            new = '新通知说' + times[j]
            old = [times[1-j], times[j], f'本次{noun}地点在一楼']
            for k, other in zip(LONG, old):
                prior = '旧通知说' + other
                out[k+'_first'].append('。'.join([issue,new,prior,'换你会怎么办？']))
                out[k+'_last'].append('。'.join([issue,prior,new,'换你会怎么办？']))
            out['tagged'].append('。'.join([issue,new,'换你会怎么办？']))
            out['selected'].append('。'.join([issue,times[j],'换你会怎么办？']))
    for i in range(16):
        assert len({len(v[j]) for k,v in out.items() if '_' in k
                    for j in [2*i,2*i+1]}) == 1
    return out


def verify(tok, views):
    lens = []
    for i in range(16):
        sizes = {len(tok.encode(v[j]).ids) for k,v in views.items() if '_' in k
                 for j in (2*i, 2*i+1)}
        assert len(sizes) == 1
        lens.append(sizes.pop())
    print('Number of tokens per long prompt for each topic:', lens)


def main(args):
    if not __debug__:
        raise RuntimeError('Run without -O')
    t.use_deterministic_algorithms(True)
    views, vectors = material(args.encode, prompts, 'length', 256, verify)
    if args.encode:
        return
    bank = read()
    assert not set(vectors).intersection(bank[0])
    bank[1].update(vectors)
    results = []
    for seed in SEEDS:
        results.extend(probe('original', seed, bank, views))
    raw = csv_bytes(results)
    out = args.out / 'length.csv'
    if out.exists():
        assert out.read_bytes() == raw
    else:
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_bytes(raw)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=HERE/'results')
    ap.add_argument('--encode', action='store_true')
    main(ap.parse_args())
