"""Recount selected published results. Python 3.9+, no network or model weights.

Full simulation of the weight swaps is separate, see experiments/REPRODUCE.md.
"""
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

LAB = Path(__file__).resolve().parents[1] / 'experiments' / 'research'


def check(label, value, expected):
    if value != expected:
        raise ValueError(f'{label} | got {value!r}, expected {expected!r}')


def summary(path):
    return json.loads((LAB / path).read_text(encoding='utf8'))


def learning():
    scores = summary('35/results/sleep/scores.json')['interleaved']['local']
    for kind, expected in [('explicit', 55), ('implicit', 13)]:
        check(kind, scores[kind]['correct_groups'], expected)
        check(kind + ' rate', round(scores[kind]['four'] * 240, 8), expected)
    print('35  Stored scores: 55/240 explicit, 13/240 implicit (four directions correct).')


def independence():
    # Pair on map ids so that equal averages cannot hide opposite changes.
    pairs = {}
    with (LAB / '37/results/runs.csv').open(encoding='utf-8-sig', newline='') as inp:
        for row in csv.DictReader(inp):
            mode = row['mode']
            if row['sample'] != 'holdout' or not row['birth'] or mode not in ('free', 't45m24'):
                continue
            gain = int(row['firstGain'] or 1001)
            zero = int(row['firstZero'] or 1002)
            ok = int(gain <= 90 and gain < zero)
            check('first gain before exhaustion', ok, int(row['positiveBeforeZero']))
            observations = pairs.setdefault(row['id'], {})
            check('duplicate mode', mode in observations, False)
            observations[mode] = ok
    counts = Counter((v['free'], v['t45m24']) for v in pairs.values())
    check('37 paired', counts, {(1, 1): 268, (0, 1): 15, (1, 0): 15, (0, 0): 2})
    print('37  300 matched maps: 268 both, 15 follow only, 15 immediate only, 2 neither.')


def visibility():
    total = summary('38/results/visibility.json')['total']
    check('front-only complete', (total['moving'], total['complete']), (11486, 0))
    held = summary('38/results/summary.json')['held']['late']
    rates = [round(held[k] * 100, 1) for k in ('hitImage', 'hitMotor', 'hit', 'hitCount')]
    check('38 held, final six steps', rates, [46.3, 62.3, 90.9, 98.0])
    print('38  Stored held-out rates: 46.3%, 62.3%, 90.9%, 98.0%.')


def branches():
    observed = set()
    counts = Counter()
    with (LAB / '39/results/repeat.jsonl').open(encoding='utf8') as inp:
        for line in inp:
            row = json.loads(line)
            observed.add(row['id'])
            counts['maps'] += 1
            if row['birth'] is None:
                continue
            counts['birth'] += 1
            route = row['route']
            if route is None:
                counts['noFork'] += 1
                continue
            if route <= 45:
                counts['by45'] += 1
                continue
            counts['late'] += 1
            first = row['first']
            choices = {first['to'], first['from']}
            counts['firstPurple'] += int('P' in choices and len(choices) > 1)
            counts['firstPhysical'] += int(row['act'] == route)
            if row['early']['eaten'] != row['hidden']['eaten']:
                counts['different'] += 1
                counts['neitherPurple'] += int('P' not in choices)
            if row['id'] == 44331:
                check('44331 first', (row['birth'], route, first['to'], first['from']),
                      (625, 95, 'P', 'Z'))
                check('44331 contacts', (first['seenHits'], first['offHits']),
                      ([[96, 108, 50]], [[102, 108, 50]]))
    check('39 map ids', observed == set(range(20001, 52769)), True)
    stored = summary('39/results/repeat-summary.json')
    expected = dict(maps=32768, birth=6830, by45=255, noFork=6452, late=123,
                    firstPurple=6, firstPhysical=106)
    for key, value in expected.items():
        check(key, counts[key], value)
        check('published total ' + key, stored[key], value)
    check('39 later counts', (counts['different'], counts['neitherPurple']), (76, 72))
    check('39 total maps', summary('39/results/audit.json')['uniqueSeeds'], 43264)
    print('39  32,768 maps, 6,830 births: 255 early, 123 late, 6,452 unchanged.')
    print('    6 first switches involving purple. Later intake differed in 76 pairs,')
    print('    including 72 with no purple choice at the first split.')


def wiring():
    if not __debug__:
        raise RuntimeError('44 requires Python without -O')
    root = LAB / '44'
    sys.path.insert(0, str(root))
    try:
        from audit44 import audit
        from notice_audit44 import count as notices
        from length_audit44 import count as equal_lengths
        from probe_audit44 import count as probe
    finally:
        sys.path.pop(0)
    folder = root / 'results'
    graphs, versions, length = audit(folder), notices(folder), equal_lengths(folder)
    probes = probe(folder)
    for name, data in (('summary', graphs), ('notice-summary', versions), ('length-summary', length),
                       ('probe-summary', probes)):
        if data != summary(f'44/results/{name}.json'):
            raise ValueError(f'44 divergent recount: {name}')
    totals = {k: v['panels']['both']['all'] for k,v in graphs['layouts'].items()}
    baseline, five = totals['original'], totals['five']
    check('44 before and after', (baseline['pre'], baseline['post'], baseline['changed_since_pre']),
          (6, 57, 828))
    check('44 five-dimensional', (five['post'], five['direction_changes']), (58, 112))
    check('44 paired change', five['vs_original'], dict(gained=12, lost=11, both=46, neither=443))
    check('44 same wiring', totals['five'] == totals['seven_same'] == totals['ten_same'], True)
    scores = versions['original']['both']['scores']
    check('44 different deadlines', [scores[k]['complete'] for k in ('new_first','new_last','new_only')],
          [0, 1, 143])
    check('44 equal length, both orders', length['both']['both_orders'],
          dict(conflict=0, agree=138, place=54))
    counts = length['both']['scores']
    check('44 equal length, selected', counts['selected']['complete'], 161)
    bge = probes['15min']['shared']['BGE']
    check('44 readouts', [bge[k]['single'] for k in ('L','T','direct','composed')], [39,37,32,32])
    check('44 paired probes', (bge['both_components_correct'], bge['wrong_direct_but_both_right'],
          bge['double_errors_cancel']), (22,8,10))
    page = (LAB.parents[1] / 'docs/cognition/index.html').read_text(encoding='utf8')
    display = json.JSONDecoder().raw_decode(page.split('const counts=', 1)[1])[0]
    check('44 interactive diagram', display, {key: counts[mode]['hits_by_column'] for key, mode in
          [('first', 'conflict_first'), ('last', 'conflict_last'), ('part', 'selected')]})
    print('44  512 matched groups: 57 original, 58 five-dimensional (+12/-11).')
    print('    Equal length, both orders: 0 conflict, 54 location, 138 agreement. Diagram verified.')
    print('    64 probes: 22 with both positions correct, 8 of those miss the deadline directly.')


def cubes():
    if not __debug__:
        raise RuntimeError('45 requires Python without -O')
    root = LAB / '45'
    sys.path.insert(0, str(root))
    try:
        from audit45 import audit
        report = audit(root / 'results')
    finally:
        sys.path.pop(0)
    if report != summary('45/results/summary.json'):
        raise ValueError('45 divergent recount')
    check('45 late limit', report['limit'], dict(tables=729, max_hits=12, max_both=3))
    check('45 period', report['geometry']['period'], 72)
    check('45 late ceiling in finite control', report['finite']['late']['hits'], 10368)
    check('45 aligned perfect pairs', [report['swap'][x]['selected']['after'] for x in
          ('first', 'repeat')], [{'18': 72}, {'18': 56}])
    check('45 frozen decodability', [report['protocol']['all_sum'].get(k, 0) for k in
          ('already', 'outside_only', 'either', 'inside_only', 'neither')], [4, 0, 0, 96, 28])
    for key, results in [('original', [4, 4, 4, 100, 0]), ('fresh', [1, 1, 1, 20, 0])]:
        scores = report['repair'][key]
        arms = ('frozen', 'continue', 'outer', 'inner', 'shuffled')
        check('45 complete loops ' + key, [scores[a]['perfect_trajectory'] for a in arms], results)
    print('45  Ternary cubes: 12/18 late limit. 72-step success 4 to 100 of 128, 1 to 20 of 32.')


def feedback():
    # Some checks have sibling imports with repeated names. Use isolated module paths.
    for number in range(46, 58):
        home = LAB / str(number)
        files = [f'audit{number}.py']
        if number == 56:
            files.append('audit_silence56.py')
        for file in files:
            subprocess.run([sys.executable, '-B', file], cwd=home, check=True)
    subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('feedback_report.py'))],
                   check=True)


if __name__ == '__main__':
    learning()
    independence()
    visibility()
    branches()
    wiring()
    cubes()
    feedback()
