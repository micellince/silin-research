"""Independently tally prompt matches, reversals and paired deltas."""
import argparse
import json
from pathlib import Path
from audit44 import ROOT, PANEL, GOLD, four, rows

KEYS = ('conflict_first', 'conflict_last', 'agree_first', 'agree_last',
        'place_first', 'place_last', 'tagged', 'selected')


def count(folder):
    data = rows(folder/'length.csv',lambda r:(int(r['seed']), int(r['topic'])),512)
    raw = (ROOT/'length-text.txt').read_text(encoding='utf8').splitlines()
    assert len(set(raw)) == len(raw) == 256
    for topic in range(16):
        assert len({len(raw[32*i+2*topic+j]) for i in range(6) for j in (0,1)}) == 1
    for row in data.values():
        assert row['layout'] == 'original'
        assert all(set(row[k]) <= set('+-0') and len(row[k]) == 4 for k in KEYS)

    def group(seeds):
        signs = {k:[data[s,j][k] for s in seeds for j in range(1,17)] for k in KEYS}
        scores = {}
        for key, values in signs.items():
            s = ''.join(values)
            # Per-column hits support the diagram when the two rows are swapped.
            hits = [sum(v[i] == GOLD[i] for v in values) for i in range(4)]
            scores[key] = dict(complete=values.count(GOLD), hits_by_column=hits,
                               single=sum(a==b for a,b in zip(s,GOLD*len(values))),
                               undecided=s.count('0'))
            assert sum(hits) == scores[key]['single']
            if '_' in key:
                other = 'conflict_' + key.split('_')[-1]
                scores[key]['vs_conflict'] = four(signs[other],values)
        pairs = {tag:four(signs[tag+'_first'], signs[tag+'_last'])['both']
                 for tag in ('conflict','agree','place')}
        return dict(groups=len(seeds)*16, scores=scores, both_orders=pairs)
    return {k:group(p) for k,p in [('first',PANEL[:16]), ('repeat',PANEL[16:]), ('both',PANEL)]}


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=Path, default=ROOT/'results')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    data = count(args.dir)
    out = args.dir/'length-summary.json'
    if args.write and not out.exists():
        out.write_text(json.dumps(data, indent=2)+'\n', encoding='utf8')
    assert json.loads(out.read_text(encoding='utf8')) == data
    for key in KEYS:
        a = data['both']['scores'][key]
        print(key, 'first, repeat, combined, single hits',
              *(data[p]['scores'][key]['complete'] for p in data), a['single'])
    print('Strict across both positions',data['both']['both_orders'])


if __name__ == '__main__':
    main()
