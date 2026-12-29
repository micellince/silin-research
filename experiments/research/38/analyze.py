"""No dependencies. Rebuild motion labels from the two observed body positions.
Re-run the online softmax in Python, and resample *maps* for paired intervals.
"""
from pathlib import Path
import csv, json, math, random, statistics
from collections import Counter, defaultdict
out=Path(__file__).resolve().parent/'results'
def read(name):
    return [json.loads(line) for line in (out/(name+'.jsonl')).read_text().splitlines()]
maps=read('maps')
sights={r['id']:r['frames'] for r in read('sights')}
changes={r['id']:r['steps'] for r in read('changes')}
assert list(sights)==list(changes)==[r['id'] for r in maps if r['birth']]
assert [v['id'] for v in maps]==list(range(1,2305))
cells=[(a,b) for a in [0,1,2,3,4,5,-1,-2,-3,-4,-5] for b in range(-5,6) if 0<a*a+b*b<=25]
kinds=[(0,0),(1,0),(0,1),(-1,0),(0,-1)]
def rel(p,q,d):
    a,b=q%31-p%31,q//31-p//31
    return [(a,b),(b,-a),(-a,-b),(-b,a)][d]
def choice(ps):
    return max(range(len(ps)),key=ps.__getitem__)
class Model:
    def __init__(self,mode):
        self.w=defaultdict(lambda:[0.]*6)
        self.mode=mode
    def read(self,z,a):
        x=['bias']
        if self.mode!='motor': x.append(z)
        if self.mode!='image': x.append(a)
        if self.mode=='full':x.append((z,a))
        score=[sum(self.w[f][i] for f in x) for i in range(6)]
        val=[math.exp(v-max(score)) for v in score]
        return x,[v/sum(val) for v in val]
    def update(self,x,ps,k):
        for f in x:
            for i in range(6):self.w[f][i]+=1.35*((i==k)-ps[i])/len(x)
def close(a,b):
    assert abs(a-b)<1e-10,(a,b)
def avg(xs):
    return statistics.mean(xs)
def ci(diff,seed):
    r=random.Random(seed)
    s=sorted(avg(r.choices(diff,k=len(diff))) for _ in range(4000))
    return [avg(diff),s[99],s[3899]]
cols=('full','image','motor','hit','hitImage','hitMotor','hitStay','ifWait','hitCount')
extra=[]
for row in maps:
    if not row['birth']:continue
    id=row['id'];frames=sights[id]
    models={name:Model(name) for name in ['full','image','motor']}
    counts=defaultdict(Counter)
    actions=[a for a in changes[id] if a['carried']]
    assert len(actions)==row['together']==len(frames)-1==row['release']-row['birth']
    assert frames[0][0]==row['birth'] and frames[0][1:3]==[14,14]
    assert row['frames']==row['seen']==row['childSeen']==len(frames)
    assert sum(cells[t[1]][0]<0 for t in frames)==row['rear']
    assert all(cells[t[2]]==(1,0) for t in frames)
    assert row['firstStep'] and row['atFirstStep']==49
    bucket=[]
    for old,new,step in zip(frames,frames[1:],actions):
        t,z,_,p,d,c,_,_,_=old
        assert t+1==new[0]==step['t'] and z==step['from'] and step['key']==new[7]
        assert cells[z]==rel(p,c,d)
        k=kinds.index(rel(c,new[5],d))
        goal=kinds.index(rel(c,p,d))
        assert k==step['k'] and goal==step['goal']
        assert step['moved']==(new[3]!=p)
        if step['moved']:assert new[5]==p and new[1]==49
        for mode,predictor in models.items():
            key=step['key']
            x,ps=predictor.read(z,key)
            close(ps[k],step[mode])
            assert int(choice(ps)==k)==step[{'full':'hit','image':'hitImage','motor':'hitMotor'}[mode]]
            if mode=='full' and step['moved']:
                close(predictor.read(z,'S')[1][goal],step['ifWait'])
            predictor.update(x,ps,k)
        # 事后加的朴素计数对照，同位置、同动作中过去最常见的位移。没见过时猜静止。
        count=counts[z,step['key']]
        step['hitCount']=int(choice([count[i] for i in range(6)])==k)
        count[k]+=1
        if step['moved']:bucket.append(step)
    assert len(bucket)==row['moves']>=24
    details={'id':id,'phase':row['phase'],'birth':row['birth'],'release':row['release'],
             'frames':len(frames),'front':row['front'],'full':row['seen'],'firstStep':row['firstStep']}
    for name,steps in [('early',bucket[:6]),('late',bucket[-6:])]:
        for key in cols:details[name+'_'+key]=avg(s[key] for s in steps)
    # 事后追问。独立后第一拍仍已成功向前走，且上一拍另一点就在邻格的子集。
    # 条件筛选不代表所有个体。直接读已保存的事前预测，不将独立日期传回网络。
    separate=[r for r in changes[id] if not r['carried']]
    q=separate[0] if separate and separate[0]['t']==row['release']+1 else None
    details.update(firstFree=q['fill'] if q else None,steppedIn=int(q['goal']==q['k']) if q else None)
    # 冻结交接时的参数，对同一张背后有一点的局部图给两个假设动作，不进行更新。
    details.update(fwd=models['full'].read(49,'F')[1][1],wait=models['full'].read(49,'S')[1][1])
    extra.append(details)
with (out/'pairs.csv').open('w',newline='') as stream:
    w=csv.DictWriter(stream,fieldnames=list(extra[0]),lineterminator='\n');w.writeheader();w.writerows(extra)
def summarize(phase):
    batch=[r for r in maps if r['phase']==phase]
    b=[r for r in batch if r['birth']]
    rows=[r for r in extra if r['phase']==phase]
    independent=[r for r in rows if r['firstFree'] is not None]
    result={'maps':len(batch),'births':len(b),'reasons':dict(Counter(r['reason'] or 'ok' for r in batch))}
    for col in ('frames','seen','front','rear','childSeen','birthMidPlan','moves','decisions','changed',
                'childDecisions','childChanged','postNear','postFill','postExpected'):
        result[col]=sum(r[col] for r in b)
    result['birthInFront']=sum(r['birthSeen'] for r in b)
    result['firstMoveBehind']=sum(r['atFirstStep']==49 for r in b)
    result['actualShift']=sum(r['diverged'] is not None for r in b)
    result['whileAttached']=sum(r['diverged'] is not None and r['diverged']<=r['release'] for r in b)
    result['changedParents']=sum(r['changed']>0 for r in b)
    result['shiftedActions']=sum(r['actionDiff'] is not None for r in b)
    result['sameFirstStep']=sum(r['firstStep']==r['birth']+1 for r in b)
    for prefix in ('early','late'):
        result[prefix]={k:avg(d[prefix+'_'+k] for d in rows) for k in cols}
    result['paired']={}
    for j,(a,c) in enumerate([('late_full','early_full'),('late_hit','early_hit'),('late_hit','late_hitImage'),('late_hit','late_hitMotor'),('late_hit','late_hitCount'),('fwd','wait')]):
        result['paired'][a+'-'+c]=ci([r[a]-r[c] for r in rows],38500+j+10*(phase=='held'))
    result['firstIndependent']={'n':len(independent),'predicted':avg(r['firstFree'] for r in independent),'filled':sum(r['steppedIn'] for r in independent)}
    result['frozenProbe']={k:avg(r[k] for r in rows) for k in ('fwd','wait')}
    return result
answer={k:summarize(k) for k in ['main','held']}
(out/'summary.json').write_text(json.dumps(answer,indent=2)+'\n')
print('Python motion replay OK',sum(r['frames']-1 for r in extra),'ordered transitions')
for k,v in answer.items():
    print(k,v['births'],v['frames'],v['firstIndependent'],v['frozenProbe'])
    print('late accuracy',v['late']['hit'],'lookup',v['late']['hitCount'])
