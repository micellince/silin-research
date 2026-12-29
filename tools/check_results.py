"""Recount selected published results. Python 3.9+, no network or model weights.

Full simulation of the weight swaps is separate, see experiments/REPRODUCE.md.
"""
import csv
import json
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


if __name__ == '__main__':
    learning()
    independence()
    visibility()
    branches()
