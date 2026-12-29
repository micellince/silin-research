"""Rebuild one specific pair from text. Only the fixture adapter knows the row IDs."""
import argparse
from pathlib import Path
import tempfile
import torch as t
import numpy as np
from session35 import Session, BGE_ID
from network35 import normalize
from demo35 import encoder


HERE=Path(__file__).resolve().parent


def read():
    with np.load(HERE/'example35.npz') as bank:
        text=bank['text'].tolist()
        data={s:t.tensor(x) for s,x in zip(text,bank['raw'])}
        return text,data,{k:bank[k] for k in bank if k not in ('text','raw')}


def choose(v):
    label='自己试' if v>1e-6 else ('先请教' if v< -1e-6 else '未决定')
    return f'{label} ({v:+.3f})'


def run(scene=4,live_encoder=False):
    sentences,cache,s=read()
    encode=encoder() if live_encoder else cache.__getitem__
    seed=int(s['seed'])
    prompt=[sentences[i] for i in s['probe'].reshape(16,2)[scene-1]]
    print('主题',s['themes'][scene-1])
    for q in prompt: print(' ',q)
    print('正值偏自己试，负值偏先请教。方向由未见过的四对说法测量。')
    for label,story in zip(('甲','乙'),s['habit']):
        loop=Session(encode,seed,encoder_id=BGE_ID)
        for q,r in story:
            loop.finish(loop.begin(sentences[q]),sentences[r])
        before=[loop.begin(q).signals for q in prompt]
        result=loop.sleep()
        if result!=(True,False):
            raise RuntimeError('Unexpected habit split')
        after=[loop.begin(q).signals for q in prompt]
        # This probe is deliberately separate from the API and evaluated last.
        # A caller would normally pass only a few trits or an optional Memory hit.
        subject=loop._subject.person
        references=t.stack([loop._sense(sentences[i]) for i in s['anchors']])
        anchors=normalize(subject.reply_codes(references))
        def gap(x):
            scores=(normalize(x) @ anchors.T).view(4,2)
            return float((scores[:,0]-scores[:,1]).mean())
        for condition, a, b in zip(('紧','宽'),before,after):
            assert t.equal(a.whole,b.whole) and t.equal(a.contribution,b.contribution)
            print(f'{label}·{condition}  内容 {choose(gap(a.contribution))}   倾向 {choose(gap(a.displacement))} → {choose(gap(b.displacement))}')
        assert loop.turn==92
    print('同题不同前文，使用可选的 Memory 查询')
    separate=Session(encode,seed,encoder_id=BGE_ID)
    for q,r in s['episodes']:
        separate.finish(separate.begin(sentences[q]),sentences[r])
    if not separate.sleep()[1]:
        raise RuntimeError('Missing context correction')
    pool=[sentences[j] for j in s['catalog']]
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'saved'
        separate.save(path)
        for i,clue in enumerate(s['clues']):
            # Independent branches restored from the SAME subject and moment.
            restored=Session.load(path,encode,encoder_id=BGE_ID)
            restored.finish(restored.begin(sentences[int(s['open'])]),sentences[clue])
            question=sentences[int(s['ask'])]
            pending=restored.begin(question)
            prepared=restored.prepare(pool)
            result=restored.recall(pending,prepared,contextual=True)
            hit=int(result.result.choice.item())
            if hit<0:
                print(sentences[clue],question,'未通过门槛，拒答')
                continue
            assert result.contextual and hit==int(s['answers'][i])
            assert s['catalog'][hit] in s['episodes'][:,1]
            print(sentences[clue],question,pool[hit])
            assert restored.turn==161


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=int,choices=range(1,17),default=4)
    p.add_argument('--with-encoder',action='store_true')
    options=p.parse_args()
    run(options.scene,options.with_encoder)
