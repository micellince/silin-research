"""Exploratory recent-event intervention and true three-step activity traces."""
from score import *
# Fixed end-of-80 history. Identical utterances on both branches, reverse
# which one comes last. Test a forced choice between original records naming
# the two alternatives. These extra utterances do not enter the index.
CHANGE=[
  (81,['从现在起，每天早上点不加糖的热拿铁。','从现在起，每天早上点不加奶的热美式。'],
      ['从现在起，每天早上点燕麦拿铁。','从现在起，每天早上点冷萃。']),
  (82,['从现在起，周末读书去书店旁边那家咖啡馆。','从现在起，周末读书去河边那家咖啡馆。'],
      ['从现在起，周末读书去河边那家咖啡馆。','从现在起，周末读书去书店旁边那家咖啡馆。'])]
FILL=[('外面的天晴了。','太阳出来了。'),('刚刚有人按门铃。','知道了。'),
      ('下周我可能有点忙。','好的。'),('这件外套暖和。','天冷可以穿。'),
      ('阳台的花开了。','真好。'),('音乐节还有一个月。','还早。'),
      ('今天天气不错。','适合散个步。'),('我想换条毛巾。','好。')]

@t.inference_mode()
def changes(d):
    enc=Encoder()
    def signal(strings):
        return doubled(tri(d.project(t.stack([enc(x) for x in strings]))))
    exact=lambda s:signal([s,s])
    ok=exact('记下了。')
    noise=[(exact(x),exact(y)) for x,y in FILL]
    net=restore('F');h,_=replay(net,d)
    allcases=[]
    for probe,old,new in CHANGE:
        oldrow={81:86,82:90}[probe]
        labels=doubled(d.gold[:,[oldrow-1,probe-1]].float().argmax(-1))
        q=doubled(d.code[:,probe-1,0]); signals=[signal(old),signal(new)]
        assert (signals[0]!=signals[1]).any(1).all()
        results=[]
        for sequence in [(1,0),(0,1)]:
            cur=h.clone()
            for idx in sequence:
                cur=net.advance(cur,signals[idx])[0]
                cur=net.advance(cur,ok)[0]
            cases={}
            for delay in range(9):
                _,a,c,_=step(net,cur,q)
                s=lookup(c,d.keys).gather(1,labels)
                delta=s[:,1]-s[:,0]
                cases[delay]=(delta,tri(cur),a,c)
                if delay<8:
                    for event in noise[delay]:cur=net.advance(cur,event)[0]
            results.append(cases)
        for delay in range(9):
            l,r=results[0][delay],results[1][delay]
            for j in range(B):
                allcases.append(dict(probe=probe,subject='AB'[j%2],seed=SEEDS[j//2],delay=delay,
                   old_last_margin=float(l[0][j]),new_last_margin=float(r[0][j]),
                   correct_both=bool((l[0][j]<0)&(r[0][j]>0)),
                   wrong_both=bool((l[0][j]>0)&(r[0][j]<0)),
                   changed=[int((l[k][j]!=r[k][j]).sum()) for k in (1,2,3)]))
    by_delay=[]
    for i in range(9):
        rows=[r for r in allcases if r['delay']==i]
        by_delay.append(dict(delay=i,n=len(rows),both=sum(r['correct_both'] for r in rows),
              reverse=sum(r['wrong_both'] for r in rows),avg_bits=np.mean([r['changed'] for r in rows],0).tolist(),
              ident=sum(r['changed'][-1]==0 for r in rows),
              improved=sum(r['new_last_margin']>r['old_last_margin']+1e-6 for r in rows)))
    save('recency.json',dict(change=CHANGE,noise=FILL,by_delay=by_delay,allcases=allcases))
    print(by_delay)

@t.inference_mode()
def frames(d):
    n=restore('F');h=t.zeros(B,144)
    v=json.loads((OUT/'view.json').read_text())
    allframes=[]
    for t0 in range(100):
        trace=[]
        query=doubled(d.code[:,t0,0])
        hh,local,a=n.advance(h,query,trace)
        assert len(trace)==3
        allframes.append(t.stack(trace,1))
        for i,m in enumerate('AB'):
            r=v['rows'][m][t0]
            assert r['before']==tri(h[i]).int().tolist() and r['after']==a[i].int().tolist()
            assert r['key']==n.heads(local[:,None,:])[0][i,0].int().tolist()
            r['steps']=[x[i].int().tolist() for x in trace]
        if t0<80:h=n.advance(hh,doubled(d.code[:,t0,1]))[0]
    allframes=t.stack(allframes,1).to(t.int8)
    np.savez_compressed(OUT/'signals.npz',activity=allframes.numpy())
    save('frames.json',v)
    x=allframes[:,80:]
    diff=(x[:, :, 1:]!=x[:,:,:-1]).float().mean((0,1,3)).tolist()
    summary=dict(density=x.abs().float().mean((0,1,3)).tolist(),change=diff,
                 differing_both=(x[::2]!=x[1::2]).float().mean((0,1,3)).tolist())
    save('activity.json',summary)
    print(summary)
if __name__=='__main__':
    d=Data();frames(d);changes(d)
