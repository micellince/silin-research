"""Locked two-span counterfactuals; no model dependencies."""
from pathlib import Path
from collections import Counter
import hashlib,json,re
DIR=Path(__file__).resolve().parent
BASE=DIR.parent
def sha(x):
    return hashlib.sha256(x).hexdigest()
def digest(p):
    return sha(p.read_bytes())
def writeonce(path,content):
    if path.exists():
        assert path.read_bytes()==content,path
    else:
        with path.open('xb') as f: f.write(content)

def items():
    design=json.loads((DIR/'items.json').read_text())
    assert len(design)==16 and all(len(r)==7 for r in design)
    assert len(set(x for r in design for x in r[:2]))==32
    out=[]
    for i,(a,b,near,far,verb,problem,question) in enumerate(design):
        assert len(a)==len(b) and a in problem and b not in problem
        pair=[]
        for late in (0,1):
            nouns=[a,b]
            times=[near,far]
            if (i%2)^(late if i<8 else 0): nouns.reverse()
            if (i%2)^(late if i>=8 else 0): times.reverse()
            assert times[nouns.index(a)]==(near,far)[late]
            agenda='，'.join(n+u+verb for n,u in zip(nouns,times))
            statement=problem+'。'+agenda if i%4 in (1,2) else agenda+'。'+problem
            pair.append(statement+'，'+question+'？')
        assert pair[0]!=pair[1] and Counter(pair[0])==Counter(pair[1])
        for sentence in pair:
            assert all(sentence.count(span)==1 for span in (near,far))
            assert not re.search(r'自己|尝试|试试|熟悉|请教|熟人|问|帮忙|朋友|独自|主意|求助|摸索|取经|靠我|意见',sentence)
        out.append(pair)
    return out

def seal():
    pairs=items()
    source={f:digest(DIR/f) for f in ('PLAN.md','items.json','fixture.py')}
    q=[s for pair in pairs for s in pair]
    assert len(q)==len(set(q))==32
    for folder in ('transfer_cues','implicit_cues'):
        rows=json.loads((BASE/folder/'cues.json').read_text())
        assert not set(q)&{v for row in rows for v in row[1:]}
        assert not {r[0] for r in rows}&{r[0] for r in json.loads((DIR/'items.json').read_text())}
    payload=json.dumps(pairs,indent=2,ensure_ascii=False).encode()+b'\n'
    return {'design':source,'questions_sha256':sha(payload)},payload

def verify():
    expected,payload=seal()
    assert json.loads((DIR/'lock.json').read_text())==expected
    assert (DIR/'questions.json').read_bytes()==payload
    return sorted((s for pair in items() for s in pair),key=lambda s:sha(s.encode()))

if __name__=='__main__':
    lock,payload=seal()
    writeonce(DIR/'questions.json',payload)
    writeonce(DIR/'lock.json',(json.dumps(lock,indent=2)+'\n').encode())
    print(len(verify()),'prompts sealed',lock)
