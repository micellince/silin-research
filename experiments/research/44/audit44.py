"""Count matched changes directly from the public CSVs. Standard library only."""
from pathlib import Path
import argparse
import csv
import json
from collections import Counter
from statistics import median

ROOT = Path(__file__).resolve().parent
NAMES = ('original', 'reshape', 'reciprocal', 'ring', 'plane', 'volume', 'five',
         'seven_same', 'ten_same', 'ten_new', 'off')
PANEL = (19, 71, 233, 509, 997, *range(1000, 1011), *range(2000, 2016))
GOLD = '+--+'


def rows(file, keyed, count):
    with file.open(encoding='utf8', newline='') as f:
        result = {}
        for row in csv.DictReader(f):
            key = keyed(row)
            assert key not in result
            result[key] = row
    assert len(result) == count
    return result


def four(before, after):
    transitions = Counter((x == GOLD, y == GOLD) for x, y in zip(before, after))
    return dict(gained=transitions[False, True], lost=transitions[True, False],
                both=transitions[True, True], neither=transitions[False, False])


def audit(folder):
    wires = rows(folder/'circuits.csv', lambda r: (r['layout'], int(r['seed'])), 32*11)
    tests = rows(folder/'decisions.csv',
                 lambda r: (r['layout'], int(r['seed']), int(r['topic'])), 32*11*16)
    for (model, seed), w in wires.items():
        assert model in NAMES and seed in PANEL and len(w['signals_sha256']) == 64
        assert 0 <= int(w['active']) <= 2
        assert 1024 <= int(w['reach_total']) <= 1024**2
        for signal in ('A', 'B', 'C0', 'C1', 'c_shift'):
            assert 0 <= int(w[signal]) <= 64*(1024 if signal == 'A' else 256)
        if model == 'original':
            assert all(int(w[x]) == 0 for x in ('A', 'B', 'C0', 'C1'))
        if model in ('reshape', 'seven_same', 'ten_same'):
            other = 'original' if model == 'reshape' else 'five'
            assert dict(w, layout=other) == wires[other, seed]
            for i in range(1, 17):
                assert dict(tests[model, seed, i], layout=other) == tests[other, seed, i]
    for v in tests.values():
        assert all(len(v[k]) == 4 and set(v[k]) <= set('+-0') for k in ('pre','post'))

    def group(model, seeds, topics):
        keys = [(s,i) for s in seeds for i in topics]
        get = lambda m, stage: [tests[m, s, i][stage] for s,i in keys]
        before, after = get(model, 'pre'), get(model, 'post')
        base = get('original', 'post')
        changed = lambda x,y: sum(i != j for i,j in zip(''.join(x), ''.join(y)))
        differences = [sum(int(tests[model,s,i]['post'] == GOLD) -
                           int(tests['original',s,i]['post'] == GOLD) for i in topics)
                       for s in seeds]
        return dict(groups=len(keys), pre=before.count(GOLD), post=after.count(GOLD),
                    undecided=''.join(after).count('0'),
                    single_hits=sum(x==y for x,y in zip(''.join(after),GOLD*len(keys))),
                    vs_original=four(base, after), direction_changes=changed(base, after),
                    vs_pre=four(before, after), changed_since_pre=changed(before, after),
                    seeds_ahead=sum(k > 0 for k in differences),
                    seeds_behind=sum(k < 0 for k in differences),
                    median_paired_delta=median(differences),
                    vs_five=four(get('five','post'), after))
    report = {}
    for model in NAMES:
        subset = [wires[model, s] for s in PANEL]
        total = lambda field: sum(int(x[field]) for x in subset)
        report[model] = dict(
            reach3=total('reach_total')/(1024*len(PANEL)), active=total('active'),
            different_trits={k:total(k) for k in ('A', 'B', 'C0', 'C1', 'c_shift')},
            panels={p: {c: group(model, batch, topic) for c,topic in
                        [('all',range(1,17)),('explicit',range(1,9)),('implicit',range(9,17))]}
                    for p,batch in [('first',PANEL[:16]),('repeat',PANEL[16:]),('both',PANEL)]})
    result = dict(expected=GOLD, people_per_layout=64, probes_per_layout=2048,
                  cells_per_probe={'A':1024, 'B':256, 'C0':256, 'C1':256}, layouts=report)
    return result


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    opt = argparse.ArgumentParser()
    opt.add_argument('--dir', type=Path, default=ROOT/'results')
    opt.add_argument('--write', action='store_true')
    args = opt.parse_args()
    result = audit(args.dir)
    out = args.dir/'summary.json'
    if args.write and not out.exists():
        out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
    assert json.loads(out.read_text(encoding='utf8')) == result
    print('layout       reach3  pre /512  post  explicit  implicit  vs 35   flips /2048')
    for k,v in result['layouts'].items():
        b = v['panels']['both']
        a = b['all']
        c = a['vs_original']
        print(f"{k:12} {v['reach3']:6.1f}  {a['pre']:6}    {a['post']:4}     "
              f"{b['explicit']['post']:4}      {b['implicit']['post']:4}    "
              f"+{c['gained']}/-{c['lost']}    {a['direction_changes']}")


if __name__ == '__main__':
    main()
