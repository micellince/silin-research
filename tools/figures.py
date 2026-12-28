"""Silin Research · original vector figures. Run with Python >=3.9, no dependencies."""
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

OUT = Path(__file__).resolve().parents[1] / 'docs' / 'jepa'
INK, DIM, GRID = '#132E44', '#41596B', '#C8D5DC'
W, PAPER = 1040, '#FCFDFC'
# Data, prediction, target, objective, control. Line style and labels carry the same meaning.
D, P, T, C, K = 'data', 'predict', 'target', 'cost', 'control'
palette = {D: ('#295779','#EAF1F7'), P: ('#006B63','#DDF3EC'),
           T: ('#694998','#F1ECFA'), C: ('#994412','#FCEEDC'),
           K: ('#4A6071','#F1F4F5')}

class Page:
    def __init__(self, no, slug, title, tag, h, alt):
        self.no, self.slug, self.title = no, slug, title
        self.s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img" aria-labelledby="fig{no} desc{no}">',
                  f'<title id="fig{no}">{escape(title)}</title><desc id="desc{no}">{escape(alt)}</desc>',
                  '<defs>']
        for k, (stroke, _) in palette.items():
            self.s.append(f'<marker id="f{no}{k}" orient="auto" markerUnits="userSpaceOnUse" refX="10" refY="6" markerWidth="13" markerHeight="12"><path d="M1 1L10 6 1 11" fill="none" stroke="{stroke}" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/></marker>')
        self.s += ['</defs>', f'<rect width="100%" height="100%" fill="{PAPER}"/>',
                   '<g font-family="PingFang SC, Hiragino Sans GB, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
        self.text(32, 41, f'{no:02d}', 23, palette[P][0], 700, 'start')
        self.text(89, 42, title, 25, INK, 650, 'start')
        self.text(1008, 40, tag, 16, DIM, 550, 'end')
        self.rule(32,64,1008,64)
        self.h = h

    def text(self,x,y,t,size=17,col=INK,weight=450,anchor='middle'):
        self.s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{col}">{escape(t)}</text>')

    def rect(self,x,y,w,h,fill,stroke='none',r=12,sw=1.45):
        self.s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def rule(self,x,y,x2,y2):
        self.s.append(f'<path d="M{x} {y}L{x2} {y2}" fill="none" stroke="{GRID}" stroke-width="1.3"/>')

    def node(self,x,y,w,h,title,detail='',k=D):
        line,fill=palette[k]
        self.rect(x,y,w,h,fill,line)
        rows=detail.split('|') if detail else []
        center=y+h/2
        self.text(x+w/2,center+7-len(rows)*12,title,20,line,650)
        for j,row in enumerate(rows):
            self.text(x+w/2,center+31-len(rows)*12+23*j,row,16,INK)
    def arrow(self,d,k=D,dash=False,end=True):
        dash='stroke-dasharray="7 6"' if dash else ''
        marker=f'marker-end="url(#f{self.no}{k})"' if end else ''
        self.s.append(f'<path d="{d}" {marker} {dash} stroke="{palette[k][0]}" stroke-width="2.3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')

    def tag(self,x,y,t,k=K,anchor='middle',size=16):
        self.text(x,y,t,size,palette[k][0],550,anchor)

    def save(self,foot):
        self.rule(32,self.h-50,1008,self.h-50)
        self.text(32,self.h-19,foot,15,DIM,450,'start')
        self.text(1008,self.h-19,"SILIN    /    ORION",14,palette[P][0],650,'end')
        svg='\n'.join(self.s+['</g></svg>'])+'\n'
        ET.fromstring(svg)
        (OUT/f'{self.no:02d}-{self.slug}.svg').write_text(svg, encoding='utf-8')

def system():
    a=Page(1,'agent','一个智能体如何决定下一步','LeCun   /   2022   ·   系统构想',620,
           '配置器调节感知、行动者、世界模型与代价。行动者可以直接执行，也能反复试算候选行动。短时记忆保存状态和代价。')
    a.node(32,87,976,69,'配置器   Configurator','按当前任务调节下方四个模块，也接收各模块的反馈。为简明省略回传线。',K)
    for x in (114,338,600,882): a.arrow(f'M{x} 156V212',K,True)
    a.node(32,216,164,111,'感知','Perception|估计当前状态',D)
    a.node(256,216,164,111,'行动者','Actor|提出动作序列',D)
    a.node(484,216,232,111,'世界模型','World model|补全当下，推演后果',P)
    a.node(780,216,228,111,'代价   Cost','固定的即时需要|可学习的长期估计',C)
    a.arrow('M196 272H252'); a.tag(225,258,'状态',D)
    a.arrow('M420 272H480'); a.tag(452,258,'动作',D)
    a.arrow('M716 272H776',P); a.tag(748,258,'预测',P)
    a.arrow('M175 216V185H549V212',D)
    a.tag(456,179,'当前状态',D)
    a.arrow('M888 327V374H338V331',C)
    a.tag(606,363,'规划时反复比较代价，修改候选动作',C)
    a.node(32,439,386,91,'外界与身体','执行动作，得到真实的新观察',K)
    a.arrow('M281 327V435',D)
    a.tag(268,404,'执行',D,'end')
    a.arrow('M114 439V331',D)
    a.tag(102,393,'再感知',D,'end')
    a.node(484,439,524,91,'短时记忆   Short-term memory','保留当前状态、预测状态及相应代价，供后续学习使用',T)
    a.arrow('M969 327V435',T)
    a.tag(956,407,'记录状态与代价',T,'end')
    a.tag(493,414,'直接反应可从行动者走向执行',D,'start')
    a.save('原理重绘   ·   A Path Towards Autonomous Machine Intelligence，图 2–5   ·   虚线表示任务配置')

def core():
    a=Page(2,'jepa','JEPA 在哪里比较预测与现实','联合嵌入预测架构   /   通用形式',543,
           '上下文 x 经过编码和预测得到目标表征的估计。与真实 y 的编码在表征空间比较。可选潜变量 z 表示上下文不能确定的因素。')
    a.tag(32,103,'预测路径   ·   先看到的部分',P,'start',18)
    a.node(32,138,146,84,'上下文 x','已知信息')
    a.node(236,138,182,84,'编码器 E_x','得到 s_x = E_x(x)')
    a.node(485,138,211,84,'预测器 P','从 s_x 推测目标',P)
    a.node(763,138,245,84,'预测表征 ŝ_y','P(s_x, z)',P)
    for l,r,k in [(178,232,D),(418,481,D),(696,759,P)]:a.arrow(f'M{l} 180H{r}',k)
    a.node(485,266,211,80,'可选潜变量 z','容纳多种可能',K)
    a.arrow('M591 266V226',K,True)
    a.tag(32,351,'参照路径   ·   学习时能看到的部分',T,'start',18)
    a.node(32,377,146,84,'目标 y','实际观测',T)
    a.node(236,377,182,84,'编码器 E_y','提取训练目标',T)
    a.node(485,377,211,84,'实际表征 s_y','E_y(y)',T)
    a.arrow('M178 419H232',T)
    a.arrow('M418 419H481',T)
    a.node(763,312,245,149,'表征差异 D','D(ŝ_y, s_y)|评价这次预测|可用于学习',C)
    a.arrow('M696 419H759',T)
    a.arrow('M885 222V308',P)
    a.tag(32,275,'两个编码器可以共享参数，也可以不同。',K,'start')
    a.tag(32,301,'训练还要防止所有输入都映成同一个值。',K,'start')
    a.save('原理重绘   ·   LeCun，图 12–14   ·   z 表示尚未确定的因素。目标位置、已知动作可另作条件。')

def hierarchy():
    a=Page(3,'hierarchy','同一段未来，可以用两种尺度来看','H-JEPA   /   分层预测与规划设想',554,
           '底层表征向上抽象。上层低频推演，按目标代价选择抽象动作，下层把这些条件作为子目标并求具体动作。')
    a.tag(32,101,'高层   ·   跨两步预测一次，更少细节',P,'start',18)
    a.node(32,134,166,74,'高层状态','u₀',P)
    a.node(390,134,166,74,'预测 u₂','跨过 t₁',P)
    a.node(748,134,166,74,'预测 u₄','跨过 t₃',P)
    a.arrow('M198 171H386',P); a.tag(292,158,'抽象动作 b₂',P)
    a.arrow('M556 171H744',P); a.tag(650,158,'抽象动作 b₄',P)
    a.node(734,224,274,52,'总目标代价 C(u₄)','',C)
    a.arrow('M831 208V220',C)
    a.arrow('M115 396V212',D)
    a.tag(128,278,'再编码',D,'start')
    a.tag(128,305,'压缩时间与细节',D,'start')
    a.arrow('M292 171V241H409V293',C,True)
    a.arrow('M650 171V264H702V293',C,True)
    a.node(298,297,350,60,'子目标 C(s₂, b₂)','',C)
    a.arrow('M474 396V361',D)
    a.node(674,297,314,60,'子目标 C(s₄, b₄)','',C)
    for i,x in enumerate((32,211,390,569,748)):
        y=396
        a.node(x+16,y,134,55,'状态 s₀' if i==0 else '预测 s'+'₀₁₂₃₄'[i],'',D)
        if i<4:a.arrow(f'M{x+150} 423H{x+191}')
    a.arrow('M831 396V361')
    a.tag(32,481,'低层   ·   每步用一个具体动作推进，逐个检查子目标',D,'start',18)
    a.save('原理重绘   ·   LeCun，图 15–17   ·   虚线给出下层要满足的条件，图中省略动作优化的返回线。')


def patches(a,x,y,masked):
    target={2,3,8,9,14,15,19,20,25,26}
    for i in range(30):
        col, row = i%6, i//6
        c=('#448597','#4F829A','#5996A6','#215878','#377596')[(row+col*3)%5]
        if i in target: c='#EDF0F1' if masked else '#9678BB'
        a.rect(x+col*19,y+row*19,16,16,c,'none',2)

def masking():
    a=Page(4,'masking','预测被遮挡位置的特征','I-JEPA    /    V-JEPA    /    V-JEPA 2',552,
           '同一图像或视频分两路。上下文编码器读可见块，预测器拿到遮挡块的位置。目标编码器看完整输入后抽出指定位置特征，只按指数移动平均更新。')
    a.tag(32,103,'上下文分支   ·   梯度更新编码器和预测器',P,'start',18)
    patches(a,45,134,True)
    a.tag(101,257,'只送可见块',D)
    a.node(217,138,213,86,'上下文编码器','可见块 → 一组向量',D)
    a.node(497,138,222,86,'预测器','预测各目标位置的特征',P)
    a.node(793,138,215,86,'预测的特征','每个位置一个向量',P)
    a.arrow('M161 181H213'); a.arrow('M430 181H493'); a.arrow('M719 181H789',P)
    a.node(497,268,222,65,'目标位置标记','',D)
    a.arrow('M608 268V228',D)
    a.arrow('M324 224V372',T,True)
    a.tag(306,286,'参数慢更新',T,'end')
    a.tag(306,310,'EMA',T,'end')
    a.tag(32,344,'目标分支   ·   停止梯度',T,'start',18)
    patches(a,45,369,False)
    a.tag(101,490,'读完整输入',T)
    a.node(217,376,213,86,'目标编码器','先编码所有块',T)
    a.node(497,376,222,86,'取目标位置','从输出中选择对应向量',T)
    a.node(793,306,215,156,'逐位置对比','特征预测损失|在目标块上取平均',C)
    a.arrow('M161 419H213',T); a.arrow('M430 419H493',T); a.arrow('M719 419H789',T)
    a.arrow('M900 224V302',P)
    a.save('原理重绘   ·   I-JEPA 图 3–4，V-JEPA 图 3，V-JEPA 2 图 2 左   ·   图块仅示意可见与遮挡的关系。')

def ac():
    a=Page(5,'action','动作和身体状态从哪里进入网络','V-JEPA 2-AC   /   训练',647,
           '冻结视觉编码器，分别映射视觉、位姿和动作后拼接。块因果预测器只预测视觉特征。用教师强制和回喂预测得到两项损失。')
    a.node(32,97,287,86,'图像 xₜ','冻结的 ViT-g 编码每帧',D)
    a.node(377,97,284,86,'末端状态 sₜ','位置、姿态、夹爪，共 7 维',D)
    a.node(719,97,289,86,'实际动作 aₜ','相邻末端状态的变化，7 维',D)
    for x in (175,519,863):a.arrow(f'M{x} 183V233')
    a.tag(192,215,'16 × 16 × 1,408',D,'start')
    a.tag(538,215,'映射为 1 个 token',D,'start')
    a.tag(879,215,'1 个 token',D,'start')
    a.node(32,237,976,75,'分别投影到 1,024 维，按时间拼接','每步排列为  [ 1 个动作  ·  1 个末端状态  ·  256 个视觉 token ]   ×   已观测时间步',D)
    a.arrow('M204 312V354')
    a.node(32,358,344,83,'块因果 Transformer','24 层，16 头，可看同帧及过去',P)
    a.node(443,358,254,83,'保留视觉输出','移去动作和状态 token',P)
    a.node(762,358,246,83,'下一帧视觉预测','投回 256 × 1,408',P)
    a.arrow('M376 399H439',P); a.arrow('M697 399H758',P)
    a.arrow('M883 358V335H312V354',P,True)
    a.tag(598,330,'多步训练时回喂视觉预测',P)
    a.node(32,481,344,86,'实测后续帧','用同一冻结编码器得到参照',T)
    a.node(443,481,565,86,'两项损失相加，只更新动作条件预测器','输入真实历史的单步误差  +  回喂预测后的推演误差',C)
    a.arrow('M376 524H439',T); a.arrow('M885 441V477',P)
    a.save('论文与实现重绘   ·   V-JEPA 2 §3.1，图 6   ·   尺寸取自论文中的机械臂配置，视觉编码器保持冻结。')

def plan():
    a=Page(6,'planning','怎样从预测中选出动作','V-JEPA 2-AC   /   规划与执行',590,
           '当前观测和候选动作驱动预测。目标图只进入终点代价。CEM 基于代价迭代优化动作分布，最后执行首步，再次观察。')
    a.node(32,100,278,90,'现实中的当前状态','当前图像编码 zₜ 和位姿 sₜ',D)
    a.node(391,100,280,90,'让模型试走','用候选动作向前推演 H 步',P)
    a.node(748,100,260,90,'预测的终点','未来视觉表征 ẑ',P)
    a.arrow('M310 145H387'); a.arrow('M671 145H744',P)
    a.node(391,258,280,89,'CEM 动作搜索','采样多组候选动作序列',D)
    a.arrow('M531 258V194'); a.tag(547,230,'候选序列',D,'start')
    a.node(748,258,260,89,'目标代价','终点和目标的 L1 距离',C)
    a.arrow('M878 190V254',P)
    a.node(748,423,260,93,'预先给定的目标图','同一编码器得到 z_g',T)
    a.arrow('M878 423V351',T)
    a.tag(893,392,'只参与比较',T,'start')
    a.arrow('M783 347V392H609V351',C)
    a.tag(691,414,'用较优序列更新分布',C)
    a.node(32,258,278,89,'取迭代后的均值序列','只把第一个动作交给机器人',D)
    a.arrow('M391 303H314')
    a.arrow('M170 258V194')
    a.tag(185,230,'执行后重看',D,'start')
    a.tag(32,453,'实机实验   /   附录 B.2',K,'start',17)
    a.tag(32,485,'H = 1    ·    800 条候选    ·    取前 10 条    ·    迭代 10 轮',D,'start',19)
    a.tag(32,515,'每轮优化的是动作分布。推演期间模型参数保持固定。',K,'start')
    a.save('论文重绘   ·   V-JEPA 2 图 7、式 5   ·   目标是靠近指定图像，规划阶段不需要知道真实未来。')

def dot():
    a=Page(7,'dot','小圆点需要预测什么','Silin   /   已测基线与待测假说',654,
           '第27轮直接预测四项数值和一个概率。待测方案从后续主观快照学习目标表征，分开评估风险校准和行为偏好。')
    a.tag(32,105,'已测    /    第 27 轮，直接监督动作后果',D,'start',18)
    a.node(32,129,248,90,'主观快照 + 动作','328 个输入值',D)
    a.node(330,129,155,90,'隐藏层','32 个单元',D)
    a.node(535,129,258,90,'5 项输出','体力、困意、积压、风险、球数',P)
    a.node(843,129,165,90,'程序评分','另有游走分支',C)
    a.arrow('M280 174H326');a.arrow('M485 174H531');a.arrow('M793 174H839',P)
    a.tag(32,257,'同一颗紫球，困意 30 → 90。模型估计的耗尽风险从 6.24% 升到 10.06%，规则给出的概率始终为 30%。',K,'start')
    a.rule(32,286,1008,286)
    a.tag(32,328,'待测    /    对照两种训练目标，检查模型保留了什么',P,'start',18)
    a.node(32,360,248,83,'当前主观快照','编码眼前、身体与经历',D)
    a.node(330,360,246,83,'动作条件预测器','给定动作，预测后续表征',P)
    a.node(633,360,375,83,'冻结后检查能读出什么','同样的风险读出器，另测动作偏好',C)
    a.arrow('M280 401H326');a.arrow('M576 401H629',P)
    a.node(32,496,248,83,'实际后续快照','动作结束时重新观察',T)
    a.node(330,496,246,83,'目标编码器','提取实际后续表征',T)
    a.node(633,496,375,83,'训练时比较两份表征','同时检查表示是否塌缩',C)
    a.arrow('M280 538H326',T);a.arrow('M576 538H629',T)
    a.arrow('M546 443V469H752V492',P)
    a.tag(777,478,'预测表征',P,'start')
    a.save('Silin 27   ·   上半图为第 711 步前的情景试算，体力固定为 19.44   ·   下半图为实验设计，尚未训练。')

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    for draw in [system, core, hierarchy, masking, ac, plan, dot]:
        draw()
