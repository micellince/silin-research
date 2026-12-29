"""Map-paired analysis. Each resampled map carries its eight complete branches."""
from pathlib import Path
from collections import Counter
import csv, json, os, sys
os.environ['VECLIB_MAXIMUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
base=Path(__file__).resolve().parent/'results'
def load(name):
    with open(base/(name+'.jsonl'),encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()]
def save(name, rows):
    with open(base/name,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def dump(path,v):
    (base/path).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def rnum(v):return round(float(v),8)
def product(a,b):
    # Explicit sums avoid backend-dependent floating-point flags on Apple Accelerate.
    assert np.isfinite(a).all() and np.isfinite(b).all()
    out=np.einsum('ij,j...->i...',a,b,optimize=False)
    assert np.isfinite(out).all()
    return out
screen=load('screen')
assert [u['id'] for u in screen]==list(range(1,2305))+list(range(10001,18193))
arms=['solo','debit','hidden','live','flash','early','free','freeHidden']
def cohort(key):
    cohort=[x for x in screen if x['phase']==key]
    ids=[x['id'] for x in cohort if x['birth']]
    n=len(ids)
    data=load(key)
    paired=load(key+'-paired')
    flips=load(key+'-flips')
    assert len(data)==n*len(arms)
    assert [x['id'] for x in paired]==ids
    rec={a:[r for r in data if r['arm']==a] for a in arms}
    assert all([x['id'] for x in rec[a]]==ids for a in arms)
    pairs=list(paired[0]['effects'])
    summary={'phase':key,'maps':len(cohort),'families':n,'filter':dict(Counter(u['filter'] for u in cohort))}
    direct={k:sum(x['direct'][k] for x in rec['live']) for k in rec['live'][0]['direct']}
    direct.update(changedFamilies=len(set(r['id'] for r in flips)),
        purpleFamilies=len(set(r['id'] for r in flips if (r['from']=='P')!=(r['to']=='P'))),
        switches=dict(Counter(x['from']+'>'+x['to'] for x in flips)),
        scoredSwaps=sum(1 for x in flips if {x['from'],x['to']}=={'G','P'} and x['fromWhy']==x['toWhy']=='评分'),
        purpleInDual=sum(1 for x in flips if x['dual'] and (x['from']=='P')!=(x['to']=='P')))
    assert direct['changed']==len(flips)
    assert direct['up']==sum(f['from']!='P' and f['to']=='P' for f in flips)
    assert direct['down']==sum(f['to']!='P' and f['from']=='P' for f in flips)
    if key=='old':assert (direct['n'],direct['changed'])==(39748,34)
    summary['direct']=direct
    summary['first']={a:dict(Counter(x['first'] for x in group)) for a,group in rec.items()}
    # Fractions use eligible occasions, not the number of worlds. Resample whole worlds for both.
    settings={'dualPurple':('bp','both'),'dualGood':('bg','both'),'scorePurple':('bi','both'),
        'experienced':('kp','known'),'outranks':('brank','both'),'whenOffered':('pick','offer'),
        'withFoodTarget':('bp','targets')}
    totalnames=['eaten','pick','intent','offer','both','bp','bg','food','lost','won','nap','sleep','dist','turn','low','empty','blocked','endE','meanE','anyPurple','anyEmpty','anyIntent','n']
    sections={'01-45':(0,1,45),'46-180':(1,2,135),'181-350':(2,3,170),'01-180':(0,2,180),'01-350':(0,3,350),'46-350':(1,3,305)}
    metrics=list(rec['live'][0]['windows'][0])
    vals=np.array([[[[z[k] for k in metrics] for z in r['windows']] for a in arms for r in [rec[a][i]]] for i in range(n)],dtype=float)
    # Poisson or per-frame resampling would not preserve the joint data generating process.
    rng=np.random.default_rng(390701+(key=='new'))
    samples=rng.multinomial(n,np.full(n,1/n),size=4000).astype('float64')
    def intervals(diff):
        lo,hi=np.quantile(diff,[.025,.975])
        return [rnum(lo),rnum(hi)]
    def movement(v):
        return [int((v<0).sum()),int((v==0).sum()),int((v>0).sum())]
    summary['windows']={}
    lines=[]; diffs=[]
    for label,(l,h,lenT) in sections.items():
        raw=vals[:,:,l:h,:].sum(axis=2)
        raw[:,:,metrics.index('endE')]=vals[:,:,h-1,metrics.index('endE')]
        m={name:raw[:,:,j] for j,name in enumerate(metrics)}
        m['targets']=m['bp']+m['bg']
        m['meanE']=m['energy']/lenT
        for k,measure in [('anyPurple','eaten'),('anyEmpty','empty'),('anyIntent','intent')]:
            m[k]=(m[measure]>0).astype(float)
        assert np.all(m['bp']+m['bg']<=m['both'])
        for i in range(len(arms)):
            assert np.all(m['dist'][:,i]+m['turn'][:,i]+m['sleep'][:,i]<=lenT)
        keys=list(m)
        sampled=(product(samples,np.column_stack(list(m.values())))).reshape(4000,len(keys),len(arms))
        sums={k:v.sum(axis=0) for k,v in m.items()}
        sb={k:sampled[:,j,:] for j,k in enumerate(keys)}
        point={k:sums[k]/n for k in totalnames}
        bs={k:sb[k]/n for k in totalnames}
        for k,(num,den) in settings.items():
            assert np.all(sb[den]>0)
            point[k]=100*sums[num]/sums[den]
            bs[k]=100*sb[num]/sb[den]
        detail={'arms':{},'pairs':{}}
        for i,arm in enumerate(arms):
            totals={k:int(sums[k][i]) for k in ['n','offer','pick','intent','both','bp','bg','bi','brank','known','kp','kg','food','eaten','lost','won','sleep','alter','up','down','seen','anyEmpty','anyPurple']}
            av={k:rnum(v[i]) for k,v in point.items()}
            detail['arms'][arm]={'counts':totals,'averages':av}
            lines.append({'period':label,'arm':arm,'families':n,**{'sum_'+k:v for k,v in totals.items()},**av})
        for pair in pairs:
            a,b=[arms.index(v) for v in pair.split('-')]
            packed={k:[rnum(q[a]-q[b]),*intervals(bs[k][:,a]-bs[k][:,b])] for k,q in point.items()}
            direction={k:movement(m[k][:,a]-m[k][:,b]) for k in ['eaten','pick','intent','nap','sleep','dist','food','empty','low','bp','both','endE']}
            diverge={k:sum(x['effects'][pair][k] is not None and x['effects'][pair][k]<=sum([45,135,170][:h]) for x in paired) for k in paired[0]['effects'][pair]}
            detail['pairs'][pair]={'effects':packed,'directions':direction,'divergedByEnd':diverge}
            for k,(x,lo,hi) in packed.items():
                neg,equalN,pos=direction.get(k,['','',''])
                diffs.append(dict(period=label,pair=pair,metric=k,difference=x,low95=lo,high95=hi,less=neg,same=equalN,more=pos))
        summary['windows'][label]=detail
    summary['exam']={}
    tests=[]
    for j,t in enumerate([0,45,180,350]):
        def scores(a):
            return [r['exams'][j] for r in rec[a]] if a!='dot' else [r['dot'][j] for r in rec['live']]
        questions={a:scores(a) for a in arms+['dot']}
        summ={}
        for pair in pairs+['dot-live']:
            a,b=pair.split('-')
            types={}
            for field in ['head','top']:
                u=np.array([list(q[field]) for q in questions[a]])
                v=np.array([list(q[field]) for q in questions[b]])
                assert u.shape==v.shape==(n,6)
                plus=(u=='P')&(v!='P'); minus=(u!='P')&(v=='P')
                flipped=plus|minus
                diff=(plus.sum(axis=1)-minus.sum(axis=1))*100/6
                out={'all':n*6,'a':int((u=='P').sum()),'b':int((v=='P').sum()),'less':int(minus.sum()),'more':int(plus.sum()),
                     'changedFamilies':int(flipped.any(axis=1).sum()),'tiesA':int((u=='=').sum()),
                     'pp':[rnum(diff.mean()),*intervals(product(samples,diff)/n)]}
                out['byEnergy']=[(int(plus[:,i:i+2].sum()),int(minus[:,i:i+2].sum())) for i in [0,2,4]]
                types[field]=out
                tests.append([t,pair,field,out['all'],out['a'],out['b'],out['less'],out['more'],out['changedFamilies'],*out['pp']])
            margin=np.array([x['margin']-y['margin'] for x,y in zip(questions[a],questions[b])])
            types['margin']=[rnum(margin.mean()),*intervals(product(samples,margin)/n)]
            summ[pair]=types
        summary['exam'][str(t)]=summ
    save(key+'-stats.csv',lines)
    save(key+'-diff.csv',diffs)
    save(key+'-exam.csv',[dict(zip('age pair metric n chooseA chooseB less more changedMaps deltaPP low95 high95'.split(),x)) for x in tests])
    dump(key+'-summary.json',summary)
    print(key,n,direct)
    for name in ['01-45','01-350','46-350']:
        scene=summary['windows'][name];print(name)
        for a in ['solo','debit','hidden','live','free']:
            p=scene['arms'][a];c=p['counts'];print(' ',a,c['bp'],c['both'],p['averages']['dualPurple'],c['eaten'])
        for pair in ['live-hidden','debit-solo','hidden-debit','live-solo','early-hidden','live-free']:
            p=scene['pairs'][pair];e=p['effects']
            print(' ',pair,e['dualPurple'],e['eaten'],p['directions']['eaten'])
    for t in ['0','45','180','350']:
        test=summary['exam'][t];print('exam',t,[(p,test[p]['head']['less'],test[p]['head']['more']) for p in ['live-hidden','early-hidden','dot-live']])
for k in (sys.argv[1:] or ['old','new']):
    cohort(k)
