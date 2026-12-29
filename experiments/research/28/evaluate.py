"""Dev thresholds are saved before computing any test ranking. Never update from a probe."""
from score import *
from lock import make
from collections import defaultdict
LABELS={'A':'A · 原始 BGE','Acenter':'A · BGE 居中','Az':'A · 36 维浮点','Atri':'A · 36 格三值',
        'Aham':'A · 三值汉明','Ajac':'A · 三值 Jaccard','Aown':'附 · BGE 只查本人',
        'B':'B · 个人线性','Btri':'B · 三值输入线性','Bteach':'B · 参照已教提问',
        'C':'C · 浮点一步','D':'D · 三值一步','E2':'E · 两步','E3':'E · 三步','E5':'E · 五步',
        'F':'F · 三步加预测','G':'G · 打乱训练轮序','C3':'C · 浮点三步',
        'Ffloat':'F · 全浮点','F7':'F · 7×7 邻域','Fshare':'F · 共用邻域权重',
        'Fperm':'F · 打散空间位置','Fcenter':'F · 只接中心','Fread':'F · 冻结连接器',
        'Fham':'F · 汉明','Fjac':'F · 有符号 Jaccard',
        'swapState':'互换 · 快照','zeroState':'干预 · 清空快照','swapW':'互换 · 连接器',
        'swapRead':'互换 · 读出','swapAllW':'互换 · 所有权重','swapBoth':'互换 · 权重与快照'}

def pred_metrics(d,traces):
    # Held-out replies use independent branches. Only test next prompts in
    # the chronological dev segment. Each target pool contains one person's items.
    result=[]
    for n,coord,indices,shift,speaker in [('reply',3,range(80,100),0,1),('next',4,range(60,79),1,0)]:
        gold=unit(doubled(d.z[:,[i+shift for i in indices],speaker]))
        for name,arr in [('pred',t.stack([traces[i][coord] for i in indices],1)),
                         ('copy',unit(doubled(d.z[:,list(indices),1-speaker])))]:
            sims=arr@gold.mT
            diag=sims.diagonal(dim1=1,dim2=2)
            hit=sims.argmax(2)==t.arange(len(indices))
            result.append((n+'_'+name,dict(cos=float(diag.mean()),r1=float(hit.float().mean()),
                    seeds_cos=diag.reshape(len(SEEDS),-1).mean(1).tolist(),
                    seeds_r1=hit.float().reshape(len(SEEDS),-1).mean(1).tolist())))
    return dict(result)

def dev(d):
    ix=d.spans['dev']; s=baselines(d,ix)
    train={}
    for name in SPEC:
        net=restore(name);_,hist=replay(net,d)
        code=collect(hist);k=d.keys if net.hard else d.lookup['z']
        s[name]=lookup(code[:,ix],k)
        train_idx=d.spans['train']
        train[name]=mean_rows(metrics(d,train_idx,lookup(code[:,train_idx],k),[-9]*len(SEEDS))[1])
        if name=='F':
            for metric in ('ham','jac'):s['F'+metric]=lookup(code[:,ix],k,metric)
    save('train.json',train)
    config={}
    for name,scores in s.items():
        cut,rows,_=metrics(d,ix,scores)
        config[name]=dict(cut=cut,dev=mean_rows(rows))
    save('dev.json',config)

def export(d,traces,cut,summary):
    code=collect(traces)
    scores=maskscores(d,list(range(100)),lookup(code,d.keys))
    view=dict(model='F · 三值 5×5 · 三步 · 种子 19',kernel=5,steps=3,rows={},summary=summary)
    for j,m in enumerate('AB'):
        view['rows'][m]=[]
        for i,r in enumerate(d.rows[j]):
            h,act,c,_,_=traces[i]
            g=t.where(d.gold[j,i])[0].tolist()
            order=[int(k) for k in t.argsort(scores[j,i],descending=True,stable=True) if d.known[i,k]]
            rank=min([order.index(x)+1 for x in g],default=None)
            abstain=not order or float(scores[j,i,order[0]])<cut[0]
            label=[d.bank_text(k) for k in g]
            top=[dict(text=d.bank_text(k),score=float(scores[j,i,k])) for k in order[:3]]
            view['rows'][m].append(dict(r,input=d.code[j,i,0].int().tolist(),
                before=tri(h[j]).int().tolist(),after=act[j].int().tolist(),key=c[j].int().tolist(),
                gold=label,top=top,rank=rank,abstain=abstain,hit=(abstain if not g else not abstain and rank==1)))
    save('view.json',view)

def test(d):
    config=json.loads((OUT/'dev.json').read_text())
    ix=d.spans['test'];s=baselines(d,ix);predict={};representative=None
    for name in SPEC:
        net=restore(name);h,hist=replay(net,d)
        tr=branches(net,d,h,ix);code=collect(tr)
        s[name]=lookup(code,d.keys if net.hard else d.lookup['z'])
        predict[name]=pred_metrics(d,hist+tr)
        if name=='F':
            representative=hist+tr
            for metric in ('ham','jac'):s['F'+metric]=lookup(code,d.keys,metric)
            other=h[t.arange(B)^1]
            for group,model,base in [('swapState',net,other),('zeroState',net,t.zeros_like(h)),
               ('swapW',swap(net,('w',)),h),('swapRead',swap(net,('decode',)),h),
               ('swapAllW',swap(net,('w','decode','forecast')),h),
               ('swapBoth',swap(net,('w','decode','forecast')),other)]:
                s[group]=lookup(collect(branches(model,d,base,ix)),d.keys)
            assert t.equal(s['swapBoth'],s['F'][t.arange(B)^1])
    result={};summ=[];all_scores={};sensitivity={}
    for name in LABELS:
        cut=config.get(name,config['F'])['cut']
        _,m,res=metrics(d,ix,s[name],cut)
        avg=mean_rows(m)
        result[name]=dict(label=LABELS[name],avg=avg,per_seed=m,cut=cut)
        summ.append(dict(name=LABELS[name],**avg))
        print(f"{name:10}",' '.join(f"{k}={avg[k]*100:4.1f}" for k in ('r1','r3','reject','acc','pair','r1new','own')))
        all_scores[name]=res['scores'].numpy()
        if name.startswith(('zero','swap')):
            A=s['F'].argmax(-1);a=s[name].argmax(-1)
            sensitivity[name]=dict(changed_top1=float((a!=A).float().mean()),
                    became_other=float((a==A[t.arange(B)^1]).float().mean()))
    save('results.json',result);save('predict.json',predict);save('swap.json',sensitivity)
    save('bank.json',[d.bank_text(i) for i in range(len(d.bank))])
    np.savez_compressed(OUT/'scores.npz',**all_scores)
    export(d,representative,config['F']['cut'],summ)
    print('E3',predict['E3'],'F',predict['F'])

if __name__=='__main__':
    make();d=Data()
    with t.inference_mode():
        if 'test' not in sys.argv:dev(d)
        if 'dev' not in sys.argv:test(d)
