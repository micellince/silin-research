"""Recount each held-out topic without importing the model or probe code."""
from pathlib import Path
import argparse
import json
from collections import defaultdict
from audit44 import PANEL, ROOT, rows

GOAL = dict(L='++--', T='+--+', direct='+-+-', composed='+-+-')
SIGNS = {'+': 1, '-': -1, '0': 0}


def count(folder):
    items = rows(folder/'probe.csv', lambda r: (r['test'], r['layout'], r['stage'],
                 int(r['seed']), int(r['person']), int(r['topic'])), 13408)
    groups = defaultdict(list)
    for (mode, layout, stage, seed, person, topic), v in items.items():
        assert mode in ('15min','10min') and 1<=topic<=16
        if layout == 'shared':
            assert person == 0
            assert (seed==0 and stage in ('bag','positions','BGE')) or (seed in PANEL and stage=='input')
        else:
            assert layout in ('original','ten_new') and seed in PANEL
            assert person in (1,2) and stage in ('A','B','C')
        for k in GOAL:
            assert len(v[k])==4 and set(v[k]) <= set(SIGNS)
        for a,b,c in zip(v['L'],v['T'],v['composed']):
            assert SIGNS[a]*SIGNS[b] == SIGNS[c]
        if stage=='bag':
            assert all(v[k]=='0000' for k in GOAL)
        if stage=='positions':
            assert all(v[k]==GOAL[k] for k in ('L','T','composed')) and v['direct']=='0000'
        groups[mode,layout,stage].append(v)
    report = {}
    for (mode,layout,stage), data in groups.items():
        n = len(data)
        assert n == (16 if stage in ('bag','positions','BGE') else (512 if stage=='input' else 1024))
        stats = dict(groups=n, choices=n*4)
        for k, target in GOAL.items():
            votes = ''.join(r[k] for r in data)
            stats[k] = dict(single=sum(a==b for a,b in zip(votes,target*n)),
                            complete=sum(r[k]==target for r in data), undecided=votes.count('0'))
        both = sum(l==x and t==y for r in data for l,t,x,y in zip(r['L'],r['T'],GOAL['L'],GOAL['T']))
        stats['both_components_correct'] = both
        stats['double_errors_cancel'] = stats['composed']['single']-both
        stats['wrong_direct_but_both_right'] = sum(l==x and t==y and u!=z for r in data
            for l,t,u,x,y,z in zip(r['L'],r['T'],r['direct'],GOAL['L'],GOAL['T'],GOAL['direct']))
        stats['both_correct_groups'] = sum(r['L']==GOAL['L'] and r['T']==GOAL['T'] for r in data)
        assert 0 <= stats['double_errors_cancel'] <= n*4
        report.setdefault(mode,{}).setdefault(layout,{})[stage]=stats
    return report


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=Path, default=ROOT/'results')
    parser.add_argument('--write', action='store_true')
    opt = parser.parse_args()
    obj = count(opt.dir)
    out = opt.dir/'probe-summary.json'
    if opt.write and not out.exists():
        out.write_text(json.dumps(obj, indent=2, sort_keys=True)+'\n',encoding='utf8')
    assert json.loads(out.read_text(encoding='utf8')) == obj
    print('test layout stage /n   L T U (L*T)   double-errors  missed-despite-both   groups-LTU-product')
    for mode, layouts in obj.items():
        for layout, stages in layouts.items():
            for stage,z in stages.items():
                print(mode,layout,stage,z['choices'],*[z[k]['single'] for k in GOAL],
                      z['double_errors_cancel'],z['wrong_direct_but_both_right'],
                      [z[k]['complete'] for k in GOAL])
