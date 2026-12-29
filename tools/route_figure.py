"""Draw the two input histories and the decision margins for the published example."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/research/39/results/scenes.json'
INK, GRAY, SEA, VIOLET = '#132c34', '#465e67', '#08685c', '#7843ac'


def draw():
    record = next(r for r in json.loads(SOURCE.read_text(encoding='utf8')) if r['id'] == 44331)
    begin, stop = (record[key] - record['begin'] for key in ('birth', 't'))
    left, right = record['branches']
    assert stop - begin == 94
    assert all(a[:2] == b[:2] for a, b in
               zip(left['frames'][begin:stop+1], right['frames'][begin:stop+1]))
    assert left['frames'][stop][0][3] == 81.54
    assert left['chosen'] == 'P' and right['chosen'] == 'Z'
    tags = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="440" '
            'viewBox="0 0 980 440" role="img" aria-labelledby="title desc">',
            '<title id="title">地图 44331 上，前 94 拍走法相同，第 95 拍第一次分开</title>',
            '<desc id="desc">甲只在前 45 拍收到幼崽信号，乙始终收不到。第 95 拍，'
            '紫球得分减去小睡得分，甲为正，乙为负。甲去吃紫球，乙先睡六拍。</desc>',
            '<rect width="980" height="440" rx="18" fill="#f3f6f4"/>',
            '<g font-family="system-ui,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']

    def text(x, y, message, size=21, color=INK, weight=500, anchor='start'):
        tags.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                    f'font-weight="{weight}" text-anchor="{anchor}">{escape(message)}</text>')

    def line(x, y, end, bottom, color, width=2):
        tags.append(f'<path d="M{x} {y}L{end} {bottom}" stroke="{color}" stroke-width="{width}"/>')

    text(38, 53, '走了 94 拍相同的路', 31, INK, 700)
    text(940, 51, 'SILIN   /   39      ·      地图 44331', 19, GRAY, 600, 'end')
    text(290, 103, '前 45 拍', 22, SEA, 650, 'middle')
    text(713, 103, '后 49 拍', 22, GRAY, 650, 'middle')
    for i, (person, branch) in enumerate(zip('甲乙', (left, right))):
        y = 134 + i * 43
        text(38, y + 7, person, 23, INK, 650)
        codes = [frame[2] >= 0 for frame in branch['frames'][begin:stop]]
        assert codes == [i == 0] * 45 + [False] * 49
        for step, seen in enumerate(codes):
            x = 90 + 9 * step + (6 if step >= 45 else 0)
            color = SEA if seen else '#b7c7c6'
            h = 24 if seen else 12
            line(x, y - h // 2, x, y + h // 2, color, 6)
    text(90, 227, '长条表示收到幼崽信号，短条表示未收到。每条对应一次行动前的输入。', 19, GRAY)
    line(38, 251, 940, 251, '#cedbd7')
    text(38, 296, '第 95 拍的选择', 28, INK, 700)
    text(940, 294, '评分差 = 紫球评分 − 小睡评分', 20, GRAY, 500, 'end')
    x0 = 510
    line(x0, 316, x0, 415, '#88a29f')
    for i, (word, branch, color) in enumerate(zip(('甲　去紫球', '乙　先小睡'), (left, right),
                                                   (VIOLET, SEA))):
        scores = {k: max(float(v[2]) for v in branch['values'] if v[0] == k) for k in ('P', 'Z')}
        margin = scores['P'] - scores['Z']
        assert (margin > 0) == (i == 0)
        y = 342 + 48 * i
        text(38, y + 8, word, 23, color, 650)
        line(245, y, 775, y, '#d5e0dc')
        end = round(x0 + margin * 87000, 2)
        line(x0, y, end, y, color, 12)
        text(940, y + 8, f'{margin:+.6f}'.replace('-', '−'), 23, color, 650, 'end')
    tags.append('</g></svg>')
    return '\n'.join(tags) + '\n'


if __name__ == '__main__':
    (ROOT / 'docs/route-44331.svg').write_text(draw(), encoding='utf8')
