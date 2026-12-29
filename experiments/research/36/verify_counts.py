"""用 Python 标准库从全部家系重算计数，不调用 JavaScript 统计函数。"""
import gzip, json, pathlib
p = pathlib.Path(__file__).resolve().parent / 'results'
s = json.loads((p/'summary.json').read_text())
worlds = [json.loads(gzip.decompress((p/'raw'/f'{i}.json.gz').read_bytes())) for i in range(512)]
assert [r['id'] for r in worlds] == list(range(512))
updates = lives = 0
for key,group in s['byGroup'].items():
    survive = {26:[],52:[]}
    for r in worlds:
        l = r['lines'][key]
        assert len(l['baby']['row']) == 32 and len(l['history']) == 16
        for d in l['history']:
            assert 0 <= d['e'] <= 100 and 0 < d['n'] <= 1000
            updates += d['updates']
            lives += 1
        for gate in survive:
            survive[gate].append(next((i for i,h in enumerate(l['history']) if h['e']<gate),16))
    for gate,counts in survive.items():
        assert group[f'at{gate}'] == [sum(x>=i for x in counts) for i in range(17)]
    for setting,ks in [('familiar',(0,1)),('changed',(2,3))]:
        for bucket in ('all','kept'):
            items = [r['tests'][k] for r,j in zip(worlds,survive[26]) if bucket=='all' or j==16 for k in ks]
            a = group[setting][bucket]
            if not items:
                assert a is None
                continue
            ok = [(x[key]['e']>=26,x['ancestor']['e']>=26) for x in items]
            assert (len(ok),sum(x for x,y in ok),sum(y for x,y in ok),ok.count((True,False)),ok.count((False,True))) == tuple(a[c] for c in ('n','pass','base','gain','loss'))
    if key=='train':
        print('实际进入盲筛的生次',sum(min(16,x+1) for x in survive[26]))
lives += sum(len(t) for r in worlds for t in r['tests'])
assert (lives,updates)==(s['lives'],s['training'])
twins=json.loads((p/'twins.json').read_text())
assert len(worlds)==len(twins['cases'])
for r,t in zip(worlds,twins['cases']):
    assert r['id']==t['id'] and t['birthA']!=t['birthB'] and 0<t['maxChange']<=.004
    assert t['endA']==r['tests'][0]['train']['e']
    assert t['kept']==all(d['e']>=26 for d in r['lines']['train']['history'])
    assert t['first']==-1 or 1<=t['first']<=1000 and t['left']!=t['right']
for name in ('all','kept'):
    rows=[t for t in twins['cases'] if name=='all' or t['kept']]
    v=twins[name]
    assert len(rows)==v['n']
    assert sum(x['first']>0 for x in rows)==v['diverge']
    assert sum((x['endA']>=26)!=(x['endB']>=26) for x in rows)==v['winA']+v['winB']
print('checked',len(worlds),'families',lives,'lives',updates,'updates')
