"""Paired counts for the follow-up. No model imports."""
import argparse
import json
from pathlib import Path
from audit44 import ROOT, PANEL, GOLD, four, rows

MODELS = ('original', 'five', 'volume', 'ten_new')
VIEWS = ('new_first', 'new_last', 'new_only', 'old_only')


def count(folder):
    tests = rows(folder/'notices.csv',
                 lambda r: (r['layout'], int(r['seed']), int(r['topic'])), 32*4*16)
    for row in tests.values():
        assert all(len(row[k]) == 4 and set(row[k]) <= set('+-0') for k in VIEWS)
        assert row['old_only'] == ''.join(row['new_only'][i^1] for i in range(4))

    def measure(layout, seeds):
        x = [tests[layout,s,k] for s in seeds for k in range(1,17)]
        def signs(key):
            return [r[key] for r in x]
        def stats(key):
            group = signs(key)
            # Each row has two decisions per history: urgent and relaxed.
            pairs = [s[i:i+2] for s in group for i in (0,2)]
            return dict(complete=group.count(GOLD),
                        hits=sum(a == b for a,b in zip(''.join(group),GOLD*len(group))),
                        abstain=''.join(group).count('0'),
                        switched=sum(p in ('+-', '-+') for p in pairs),
                        correct_switches=sum(s[:2] == '+-' for s in group) +
                                         sum(s[2:] == '-+' for s in group))
        first, last = signs('new_first'), signs('new_last')
        # With fixed time order, swap only the labels: first tight vs last relaxed.
        def mismatches(a,b):
            return sum(x != y for x,y in zip(''.join(a),''.join(b)))
        opposite = [''.join(s[i^1] for i in range(4)) for s in last]
        return dict(groups=len(x), choices=len(x)*4,
                    scores={k:stats(k) for k in VIEWS},
                    move_both=mismatches(first,last),
                    change_labels=mismatches(first,opposite),
                    labels_both_right=sum(a==g and b==h for a,b,g,h in zip(
                        ''.join(first), ''.join(opposite), GOLD*len(x), '-++-'*len(x))),
                    both_orders_correct=four(first,last)['both'],
                    first_to_selected=four(first,signs('new_only')),
                    last_to_selected=four(last,signs('new_only')))
    return {layout:{key:measure(layout,seeds) for key,seeds in
                    [('first',PANEL[:16]),('repeat',PANEL[16:]),('both',PANEL)]}
            for layout in MODELS}


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    p = argparse.ArgumentParser()
    p.add_argument('--dir', type=Path, default=ROOT/'results')
    p.add_argument('--write', action='store_true')
    opt = p.parse_args()
    out = opt.dir/'notice-summary.json'
    report = count(opt.dir)
    if opt.write and not out.exists():
        out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    assert json.loads(out.read_text(encoding='utf8')) == report
    for name,stats in report.items():
        a = stats['both']
        print(name, 'groups', [a['scores'][v]['complete'] for v in VIEWS],
              'changes (position/label)', a['move_both'], a['change_labels'],
              'both orders', a['both_orders_correct'])


if __name__ == '__main__':
    main()
