"""All optional natural language encodings use the existing verified offline encoder."""
from model import ROOT, OUT, N, t, SEEDS, tri
from lab import Data, Encoder, np, digest
from probes import CHANGE, FILL
import json
import hashlib

# Generic synthetic examples are separate from both people's experiences.
# The choice strings below are inputs and memory keys, never numbered labels in the model.
TOPICS = [
 ('练字用纸','毛边纸','米字格纸'),('水彩底色','赭石色','钴蓝色'),('拼图块数','五百片','一千片'),
 ('相机镜头','长焦镜头','广角镜头'),('木工材料','白橡木','松木'),('蜡笔盒','铁盒','塑料盒'),
 ('模型底座','方形','圆形'),('画框','原木色','深黑色'),('纪念章材质','红铜','银色合金'),
 ('地图标记','三角形','五角星'),('风筝图案','燕子','蝴蝶'),('漫画边框','虚线','实线'),
 ('展品编号','英文大写','罗马数字'),('泥塑大小','巴掌大','半米高'),('信封封口','火漆','贴纸'),
 ('拼布花纹','格纹','波点'),('字帖字体','隶书','行书'),('摆件造型','猫头鹰','小鹿'),
 ('纸雕主题','山峰','海浪'),('乐队名字','南风','北极星'),('剪辑转场','淡出','硬切'),
 ('海报方向','横版','竖版'),('录音格式','无损格式','压缩格式'),('笔尖粗细','细尖','粗尖'),
 ('合奏乐器','小提琴','长笛'),('封面插图','树林','海滩'),('明信片背景','夜空','日出'),
 ('橡皮章','文字章','图案章'),('模型比例','一比五十','一比一百'),('展览灯光','暖黄光','白光'),
 ('胶带宽度','一厘米','三厘米'),('开场节目','独奏','合唱')]
ASK = [
 ('{s}现在用的什么？','{s}最早定的是什么？'),('我最后选的{s}是哪种？','我最初选的{s}是哪种？'),
 ('现在说到{s}，应该按哪个来？','还没改变主意以前，{s}选的是哪个？'),
 ('帮我想想，{s}后来改成了什么？','刚开始说{s}的时候，我想用哪个？'),
 ('{s}按最近的安排，给我复述一下。','{s}按最开始的安排，给我复述一下。'),
 ('接下来{s}都用哪一种？','起先{s}准备选哪一种？'),
 ('上次说完，{s}现在确定选哪个？','第一次说到{s}，当时定的是哪个？'),
 ('我新定的{s}是哪个来着？','改之前的{s}都用什么来着？')]
OK = '记下了。'


def examples():
    return [dict(choices=[f'以后{s}就选{v}。' for v in (a,b)],
                 now=ASK[i%len(ASK)][0].format(s=s),first=ASK[i%len(ASK)][1].format(s=s))
            for i,(s,a,b) in enumerate(TOPICS)]


def encode(items,tag,d):
    strings = sorted({text for row in items for text in (*row['choices'],row['now'],row['first'])})
    path = ROOT/(tag+'.npz')
    if not path.exists():
        enc=Encoder()
        np.savez_compressed(path,strings=strings,emb=np.stack([enc(s).numpy() for s in strings]))
    with np.load(path) as z:
        assert z['strings'].tolist()==strings
        code=tri(d.project(t.from_numpy(z['emb'])))
    m=dict(zip(strings,code))
    return t.stack([t.stack([m[s] for s in (*row['choices'],row['now'],row['first'])]) for row in items])


def extras(d):
    with np.load(ROOT.parent/'29'/'probe_inputs.npz') as z:
        return dict(zip(z['texts'].tolist(),tri(d.project(t.from_numpy(z['emb'])))))


def pre_material(d):
    return encode(examples(),'school',d), extras(d)[OK]


def held_material(d):
    raw = ROOT/'heldout.json'
    assert digest(raw)=='c89e696b4af92c6a3f99a7b7d8e6f8ac2a15168a004ab79344794e5982cfb7fd'
    items=json.loads(raw.read_text())
    assert len(items)==24 and len({x for row in items for x in row['choices']})==48
    assert all(len(r['choices'])==2 and r['now']!=r['first'] for r in items)
    assert not {v for r in examples() for v in [*r['choices'],r['first'],r['now']]} & {
        v for r in items for v in [*r['choices'],r['first'],r['now']]}
    return encode(items,'heldout',d)


def save(name,data):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def fingerprint(paths):
    return {str(p.relative_to(ROOT.parent)):digest(p) for p in paths}
