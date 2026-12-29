"""Describe delayed forks, one-frame interventions and read-only probes, one map at a time."""
from collections import Counter
from pathlib import Path
import json
from statistics import median

folder=Path(__file__).resolve().parent/'results'
def rows(name):
    return [json.loads(line) for line in (folder/(name+'.jsonl')).read_text().splitlines()]
def count(entities):return dict(sorted(Counter(entities).items()))
def tally(rows):return {k:sum(x[k] for x in rows) for k in rows[0]}
def signs(a):return [sum(v<0 for v in a),sum(v==0 for v in a),sum(v>0 for v in a)]
def analyze(key):
    group=lambda n:[x for x in rows(n) if x['phase']==key]
    obs=rows(key)
    cohorts={a:[r for r in obs if r['arm']==a] for a in ['early','live','hidden','debit','solo']}
    n=len(cohorts['live'])
    sw=group('shadow');flips=rows(key+'-flips');single=group('once')
    pair=rows(key+'-paired')
    assert [s['id'] for s in sw]==[s['id'] for s in cohorts['live']]
    assert [(p['id'],p['t']) for p in flips]==[(p['id'],p['t']) for p in single]
    assert all(z['effects']['flash-hidden']['route'] is None for z in pair)
    first=[r['first'] for r in sw if r['first']]
    def energy(q):
        return {'n':len(q),'transitions':count(x['high']+'>'+x['low'] for x in q),
            'after':count(x['low'] for x in q),'restored':count(x['high'] for x in q)}
    read=[r['read'] for r in sw]
    probe={**tally(read),'changedMaps':sum(r['diff']>0 for r in read),
        'purpleMaps':sum(r['plus']+r['minus']>0 for r in read),'gapMaps':sum(r['bodyGap']>0 for r in sw)}
    stats={'n':n,'first':{'all':energy(first),'both':energy([r for r in first if r['dual']])},'shadow':probe}
    def after(one):
        whole=[(f,p) for f,p in one if p['window']==45]
        a=[r['visible']['hits'] for f,r in whole];b=[r['masked']['hits'] for f,r in whole]
        return {'n':len(one),'full':len(whole),'headToPurple':sum(x['to']=='P' for x,y in one),
           'leavePurple':sum(x['from']=='P' for x,y in one),
           'sameFirstAction':sum(x['fromPath'][0]==x['toPath'][0] for x,y in one),
           'sameFirstContact':sum(bool(x and y and x[0]==y[0]) for x,y in zip(a,b)),
           'sameHits':sum(x==y for x,y in zip(a,b)),
           'purpleCount':signs([len(x)-len(y) for x,y in zip(a,b)]),
           'neverSeparate':sum(x['firstDiff'] is None for f,x in whole)}
    both=list(zip(flips,single))
    stats['immediate']={'all':after(both),'purple':after([(f,p) for f,p in both if 'P' in (f['from'],f['to'])]),
       'sleep':sum('Z' in [f['from'],f['to']] for f in flips),
       'scoredBoth':sum(x['fromWhy']==x['toWhy']=='评分' for x in flips),
       'phases':count('early' if x['d']<=45 else 'late' if x['d']<=350 else 'later' for x in flips),
       'anyPurpleOpportunity':sum(x['dual'] for x in flips if 'P' in [x['from'],x['to']])}
    stats['forks']={}
    for arm in ['early','live']:
        forks=[r for r in group('first-forks') if r['arm']==arm]
        assert len(forks)==sum(x['effects'][arm+'-hidden']['route'] is not None for x in pair)
        assert len(forks)==len(set(r['id'] for r in forks))
        late=[r for r in forks if r['d']>45]
        no=[r for r in late if not r['dot']]
        flip=[r for r in no if r['choice']==r['d']]
        assert all((r['seen']==r['swapIn'] and r['hidden']==r['swapOut']) for r in no)
        assert all(r['gap']>0 for r in no)
        stats['forks'][arm]={'moved':len(forks),'by45':len(forks)-len(late),
          'late':len(late),'lateNoDot':len(no),'latePurple':len(flip),
          'noDotTransitions':count(r['hidden']['type']+'>'+r['seen']['type'] for r in no),
          'latePurpleIds':[r['id'] for r in flip],
          'latePursue':sum(r['seen']['type']=='P' for r in flip),
          'lateLeave':sum(r['hidden']['type']=='P' for r in flip),
          'latePurplePhysicalNow':sum(r['act']==r['d'] for r in flip),
          'lateWait':[min(r['d'] for r in no),median(r['d'] for r in no),max(r['d'] for r in no)],
          'matchedSwap':len(no),'laterPurpleContactDiff':sum(r['purple'] is not None for r in no)}
    stats['tests']={}
    for j,t in enumerate([0,45,180,350]):
        for k in ['rear','early','live']:
            a=cohorts['live'] if k=='rear' else cohorts[k]
            b=cohorts['live' if k=='rear' else 'hidden']
            src=[s['exams'][j] for s in b]
            dst=[s['dot' if k=='rear' else 'exams'][j] for s in a]
            diff=lambda field:count(u+'>'+v for i,p in enumerate(src) for u,v in zip(p[field],dst[i][field]) if u!=v)
            stats['tests'][k+str(t)]={'rank':diff('head'),'firstPlace':diff('top')}
    return stats
out={k:analyze(k) for k in ['old','new']}
(folder/'extra.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
for key,q in out.items():
    print(key,q['shadow'],q['immediate']['purple'])
    print(q['forks']['early'],q['tests']['rear45'])
