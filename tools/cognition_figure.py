"""Draw the public, self-contained SVG for proposal 43. Python standard library."""
from pathlib import Path
from xml.sax.saxutils import escape
import json
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'cognition' / 'architecture.svg'
INK, MUTED, LINE = '#17343c', '#405a63', '#cfddde'
OCEAN, MINT, BLUE = '#096a60', '#e7f5ef', '#155891'
IRIS, LILAC, PAPER = '#63468c', '#f2eef9', '#f9fbfa'
out = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 1308" width="1200" height="1308" role="img" aria-labelledby="name desc">',
    '<title id="name">Silin 43 · 从一句话到一次选择，再到下一次学习</title>',
    '<desc id="desc">架构提案。在线侧先分清来源和有效期，再在同一持续状态里结合用户、自己和世界。映射给记忆、语言、行动和等待。内核与宿主分开验权。学习侧只在实际观测后核对所选分支，更新供以后使用。</desc>',
    '<defs>',
]
for name, color in [('live', OCEAN), ('later', IRIS), ('review', BLUE)]:
    out.append(f'<marker id="{name}" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M2 1L10 6 2 11" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round"/></marker>')
out += ['</defs>', '<g font-family="PingFang SC, Noto Sans CJK SC, Microsoft YaHei, sans-serif">']


def label(x, y, s, size=19, color=INK, weight=400, anchor='start', space=0):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" letter-spacing="{space}" fill="{color}">{escape(s)}</text>')


def panel(x,y,w,h,fill='white',stroke=LINE,r=14):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')


def line(d,color=LINE,width=1.5,arrow=None,dash=None):
    attrib = f' marker-end="url(#{arrow})"' if arrow else ''
    if dash:
        attrib += f' stroke-dasharray="{dash}"'
    out.append(f'<path d="{d}" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" fill="none"{attrib}/>')


def point(x,y,r,color):
    out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')


def down(x, y1, y2, later=False):
    line(f'M{x} {y1+5}V{y2-7}',IRIS if later else OCEAN,2.4,'later' if later else 'live')


def label_pair(x,y,title,caption,color=INK):
    label(x,y,title,23,color,650)
    label(x,y+34,caption,18,MUTED)


def paper(x,y,kind):
    if kind == 'event':
        panel(x+7,y-5,39,48,'#d8ece4',OCEAN,4)
        panel(x,y+2,39,48,'white',OCEAN,4)
        for i,n in enumerate((23,18,24,10)):
            line(f'M{x+7} {y+12+i*9}h{n}',OCEAN,2)
    else:
        line(f'M{x+6} {y-1}v51',OCEAN,2.1)
        for i,n in enumerate((29,20,33)):
            point(x+6,y+7+18*i,4.5,OCEAN)
            line(f'M{x+17} {y+7+18*i}h{n}',OCEAN,2)


panel(0,0,1200,1308,PAPER,'none',0)
label(56,41,'SILIN   /   43      ·      COGNITION',16,OCEAN,650,space=2)
label(56,88,'从一句话到一次选择，再到下一次学习',35,INK,700)
label(1154,42,'ORION   /   2026.12',16,MUTED,550,'end',1)
label(1154,85,'架构提案   ·   未接入运行环境',19,IRIS,550,'end')
line('M55 112H1153',LINE,1.6)

label(63,149,'当下  /  Guard 收到事件',22,OCEAN,650)
label(801,148,'只用此刻已有的证据',18,MUTED,450,'end')
label(864,149,'稍后  /  有结果才能核对',22,IRIS,650)

# Two separate sources for the current read.
for x,title,note,kind in [(64,'这次发生的事','原话、获准读数、他人动作','event'),
                          (444,'Home  ·  我的状态','经历、承诺、上次动作与间隔','state')]:
    panel(x,170,356,102)
    paper(x+19,199,kind)
    label_pair(x+88,211,title,note)
line('M242 278V291H622V278',OCEAN,2.2)
down(432,287,319)
panel(64,319,736,135,'#edf5fb','#b7d4e7')
label(86,354,'Encoder  ·  各条线索先分开',23,BLUE,650)
label(86,388,'保留来源、时间、范围与原文位置',19)
label(86,417,'新证据可以改变先前的解释',19)
line('M420 341V430','#b7d4e7')
label(448,354,'注意力  ·  按需回看',23,BLUE,650)
label(448,388,'版本明确就按规则选',19)
label(448,417,'仍有冲突就保留分歧',19)
line('M734 376a23 23 0 1 1 -21 14',BLUE,2.7,'review')
down(432,454,495)
label(449,482,'当前快照 X',17,MUTED)
panel(64,495,736,199,MINT,'#add9cc')
label(86,532,'Predictor  ·  同一个持续更新的黑盒',24,OCEAN,650)
label(86,564,'旧状态 H  +  线索 X  +  候选动作（含等待） +  时间跨度',19,INK)
# A shared network, not three hand-wired lobes.
for i in range(4):
    for j in range(3):
        for k in sorted({j, (j+i+1)%3}):
            line(f'M{106+51*i} {590+35*j}L{106+51*(i+1)} {590+35*k}', '#79af9e',1.5)
for i in range(5):
    for j in range(3):
        point(106+i*51,590+j*35,6,OCEAN if (i+j)%3 else BLUE)
for i, (name,what) in enumerate([('User','对方希望接下来怎样？'),('Self','我的经历与承诺怎样影响选择？'),('World','我这样做，可能观察到什么？')]):
    label(351,598+i*34,name,19,OCEAN,650)
    label(435,598+i*34,what,19)
down(432,694,740)
label(449,724,'候选预测 Ẑ',17,MUTED)
panel(64,740,736,89,'white','#a7cabe')
label(88,775,'映射与门控  ·  接入不同 Decoder',23,OCEAN,650)
label(88,806,'各路按需读取，也可以保持安静',19)
for i, levels in enumerate([(0,2,4),(1,2,3,4),(0,1,3),(0,2)]):
    for j in range(5):
        panel(466+84*i+12*j,770,8,26, OCEAN if j in levels else '#d9e5e2','none',2)
xs = [150, 338, 526, 714]
line('M432 834V851M150 851H714',OCEAN,2.2)
for x,(h,s1,s2) in zip(xs,[('记忆','模糊查询','申请查证来源'),('语言','原话与线索','拟调用 LLM'),('行动','工具与参数','只提出候选'),('调节','继续或等待','设回访条件')]):
    down(x,847,877)
    panel(x-86,877,172,118)
    label(x,912,h,23,OCEAN,650,'middle')
    label(x,945,s1,18,INK,400,'middle')
    label(x,972,s2,18,MUTED,400,'middle')
    line(f'M{x} 1001V1016',OCEAN,2)
line('M150 1016H714',OCEAN,2)
down(432,1011,1042)
panel(64,1042,736,93,'#fff7e8','#e2ce9d')
label(87,1078,'内核与宿主  ·  先核对，再执行',23,'#774910',650)
label(87,1112,'所有读写与外发都要验权。过期、越权或条件不全就停下。',19)
down(432,1135,1175)
panel(64,1175,736,88,'#eaf3f1','#b3d1ca')
label(87,1211,'真实世界  ·  工具、文件、设备和其他参与者',22,INK,650)
label(87,1242,'结果与变化成为下一次观测，Guard 也可以等到有事再醒。',19,MUTED)
line('M58 1220H25V221H57',OCEAN,2.3,'live')
# The observed branch is linked by the event marker, not by a look-ahead edge.
for y in [1220,222]:
    point(830,y,15,IRIS)
    label(830,y+6,'R',17,'white',650,'middle')
line('M808 1220H814',IRIS,2)
line('M846 222H860',IRIS,2,'later')
panel(867,170,292,102,LILAC,'#d2c5e4')
label_pair(889,211,'实际观测 R','与动作、证据版本对齐',IRIS)
down(1013,272,319,True)
panel(867,319,292,135,'white','#d2c5e4')
label(889,354,'目标编码器',23,IRIS,650)
label(889,388,'把亲历结果编码为 Z',19)
label(889,417,'训练时切断目标侧梯度',19,MUTED)
down(1013,454,495,True)
panel(867,495,292,199,LILAC,'#d2c5e4')
label(889,534,'对照  ·  Ẑ 与 Z',23,IRIS,650)
for i, s in enumerate(['只核对实际选择的动作','按匹配的时间跨度比较','未观测的部分跳过','回执和真实效果分开']):
    label(889,570+31*i,s,19)
line('M806 600H860',IRIS,2.4,'later','5 4')
label(832,584,'Ẑ',18,IRIS,650,'middle')
down(1013,694,740,True)
panel(867,740,292,162,'white','#d2c5e4')
label(889,777,'Sleep  ·  整理与学习',22,IRIS,650)
label(889,813,'按需修正预测和读出',19)
label(889,845,'候选工具经验证再登记',19)
label(889,877,'个人经历仍归个人保管',19,MUTED)
down(1013,902,948,True)
panel(867,948,292,187,'white','#d2c5e4')
label(889,986,'检查更新',23,IRIS,650)
for i, s in enumerate(['该改判的能否改判？','换语序会不会误改？','旧任务有没有退步？','不合格就保留原版本']):
    label(889,1021+30*i,s,19)
down(1013,1135,1175,True)
panel(867,1175,292,88,LILAC,'#d2c5e4')
label_pair(889,1211,'供以后的判断使用','不回写成当时已知的事',IRIS)
out.append('</g></svg>')
OUT.parent.mkdir(parents=True,exist_ok=True)
OUT.write_text('\n'.join(out)+'\n', encoding='utf8')

# Keep the offline page usable from a single file, with no network requests.
reader = OUT.with_name('index.html')
data = ROOT / 'experiments' / 'research' / '44' / 'results' / 'length-summary.json'
scores = json.loads(data.read_text(encoding='utf8'))['both']['scores']
counts = {k:scores[v]['hits_by_column'] for k,v in
          [('first','conflict_first'),('last','conflict_last'),('part','selected')]}
page = reader.read_text(encoding='utf8')
start, end = '<!-- diagram-start -->', '<!-- diagram-end -->'
assert page.count(start) == page.count(end) == 1 and page.count(' const counts=') == 1
page = page.split(start)[0]+start+'\n'+OUT.read_text(encoding='utf8')+end+page.split(end)[1]
page = re.sub(r' const counts=[^;]+;', ' const counts='+json.dumps(counts)+';', page)
reader.write_text(page,encoding='utf8')
