"""Recount the recorded paths. Standard library, Python 3.9 or newer."""
import json, csv, statistics, random, math
from pathlib import Path
out = Path(__file__).resolve().parent / 'results'
def read(name):
    return [json.loads(line) for line in (out/name).read_text().splitlines()]
initial = read('worlds.jsonl')
extras = read('check.jsonl')
assert [r[0]['id'] for r in initial] == list(range(1,2049))
extra = {r['id']: r for r in extras if r['id']<=2048}
hold = [r['group'] for r in extras if r['id']>2048]
assert [a[0]['id'] for a in hold] == list(range(2049,3073))
assert set(extra) == {a[0]['id'] for a in initial if a[0]['birth']}
assert len(extra)+1024==len(extras)
shadow = {r['id']: r.get('diff') for r in extras}
for a in initial:
    if a[0]['birth']: a.extend(extra[a[0]['id']]['group'])
def quant(s,q):
    a = sorted(s)
    i = (len(s)-1)*q
    f = math.floor(i)
    return round(a[f]+(a[math.ceil(i)]-a[f])*(i-f),3)
def dist(s):
    return [quant(s,v) for v in (0,.1,.5,.9,1)]
def compare(a,b,seed):
    d = [x-y for x,y in zip(a,b)]
    rng = random.Random(seed)
    diffs = [100*sum(rng.choices(d,k=len(d)))/len(d) for _ in range(4000)]
    return dict(both=sum(x and y for x,y in zip(a,b)),onlyFocus=d.count(1),
                onlyOther=d.count(-1),neither=sum(not x and not y for x,y in zip(a,b)),
                pp=round(100*sum(d)/len(d),3),interval=[quant(diffs,.025),quant(diffs,.975)])
def summarize(batch,modes,seed):
    b = [{r['mode']:r for r in a} for a in batch if a[0]['birth']]
    n = len(b)
    stats = dict(total=len(batch),births=n,noEntry=sum(a[0]['reason']=='miss' for a in batch),
                 lowOnly=sum(a[0]['reason']=='insufficient' for a in batch),
                 lowThenBirth=sum(g['t45m24']['low']>0 for g in b),birthTime=dist([a['t45m24']['birth'] for a in b]),
                 paidFrom=dist([a['t45m24']['paidFrom'] for a in b]),
                 laterPathDiff=sum(shadow[g['t45m24']['id']] is not None for g in b),
                 diffIn90=sum((shadow[g['t45m24']['id']] or 1001)<=90 for g in b),
                 groups={},paired={})
    assert stats['total']==n+stats['noEntry']+stats['lowOnly']
    assert all(set(g)==set(modes) for g in b)
    for g in b:
        for r in g.values():
            assert (r['birth'],r['id'],r['paidFrom'])==tuple(g['t45m24'][k] for k in ['birth','id','paidFrom'])
            assert 250<=r['birth']<=650 and r['paidFrom']>=60 and r['paidFrom']==52+r['after']
            assert r['reason'] is None and r['release']==r['birth']+r['together']<=910
            assert r['c270'] is not None and r['c90'] is not None and r['childN']>0
            assert r['positiveBeforeZero']==int((r['firstGain'] or 1001)<=90 and (r['firstGain'] or 1001)<(r['firstZero'] or 1002))
            assert bool(r['zero90'])==((r['firstZero'] or 1001)<=90)
            assert bool(r['zero270'])==((r['firstZero'] or 1001)+r['together']<=270)
            assert bool(r['positive90'])==((r['firstGain'] or 1001)<=90)
        assert g['t45m24']['together']==max(45,g['m24']['together'])
        assert g['duck']['together']==max(90,g['m24']['together'])
    for mode in modes:
        rows=[a[mode] for a in b]
        d={k:dist([r[k] for r in rows]) for k in
           ['together','moves','distinct','meals','childE','parentE','childP','c90','c270','p270']}
        d.update({k:sum(r[k]>0 for r in rows) for k in
           ['positiveBeforeZero','positive90','zero90','zero270','blocked90']})
        d.update(anyParentMeal=sum(r['meals']>0 for r in rows),
                 less24=sum(r['moves']<24 for r in rows),after45=sum(r['together']>45 for r in rows),
                 before45=sum(r['together']<45 for r in rows),after90=sum(r['together']>90 for r in rows),
                 firstGainWithin90=dist([r['firstGain'] for r in rows if r['positive90']]),
                 meanE270=round(statistics.mean(r['c270'] for r in rows),3))
        stats['groups'][mode]=d
        if mode!='t45m24':
            stats['paired'][mode]={}
            for k in ['positiveBeforeZero','zero90']:
                f=lambda m:[int(a[m][k]>0) for a in b]
                stats['paired'][mode][k]=compare(f('t45m24'),f(mode),seed)
                seed+=1
    return stats
allmodes=['free','t45','m24','t45m24','t90','duck','t180']
result=dict(main=summarize(initial,allmodes,37001),
            holdout=summarize(hold,['free','m24','t45m24','duck','t180'],37101))
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
with (out/'runs.csv').open('w',newline='') as fp:
    keys=list(initial[0][0].keys())
    keys=[k for k in keys if k not in ('diff','ctrlE')]+['diff','ctrlE']
    wr=csv.DictWriter(fp,fieldnames=['sample']+keys,lineterminator='\n')
    wr.writeheader()
    xmap={v['id']:v for v in extras}
    for name,batch in [('main',initial),('holdout',hold)]:
        for group in batch:
            for r in group:
                if r['mode']=='t45m24' and r['birth']:
                    r={**r,**{k:xmap[r['id']][k] for k in ('diff','ctrlE')}}
                wr.writerow(dict(sample=name, **r))
for k,ss in result.items():
    print(k,{f:v for f,v in ss.items() if f not in ['groups','paired']})
    for m,d in ss['groups'].items():
        print(m, d['together'], d['moves'][2],d['childE'][2],d['positiveBeforeZero'],d['zero90'],d['zero270'],d['blocked90'],d['meanE270'])
    for m,v in ss['paired'].items(): print(m,v)
