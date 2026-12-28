"""Build the seven figures and the offline reader. Only parses the Markdown used in this atlas."""
from pathlib import Path
from html import escape
import re
import subprocess
import sys
from urllib.parse import urljoin

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'docs' / 'jepa'
REPO = 'https://github.com/micellince/silin-research/blob/main/docs/jepa/'
SUBJECTS = ('完整智能体', '双路预测', '分层规划', '遮挡学习', '动作条件', '选择动作', '小圆点')
subprocess.run([sys.executable, str(HERE / 'figures.py')], check=True)


def inline(line):
    line = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', escape(line))
    return re.sub(r'\[([^]]+)]\(([^)]+)\)',
                  lambda m: '<a href="{}" target="_blank" rel="noopener noreferrer">{}</a>'.format(
                      urljoin(REPO, m[2]), m[1]), line)


def table(block):
    head, _, *rows = block.splitlines()
    def cells(s, tag='td'):
        return '<tr>' + ''.join(f'<{tag}>{inline(c.strip())}</{tag}>'
                                 for c in s.strip('|').split('|')) + '</tr>'
    return ('<div class="table"><table><thead>' + cells(head, 'th') + '</thead><tbody>' +
            ''.join(cells(row) for row in rows) + '</tbody></table></div>')


def render(md):
    parts, n = [], 0
    for b in md.strip().split('\n\n'):
        if b.startswith('# '):
            parts.append('<header id="top"><div class="kicker">SILIN RESEARCH　 /　 WORLD MODELS</div><h1>'
                         + inline(b[2:]) + '</h1>')
        elif b.startswith('## '):
            n += 1
            heading = b[3:].split('　', 1)[1]
            parts.append(('</header>' if n == 1 else '</section>') +
                         f'<section id="s{n}"><h2><span>{n:02}</span>{inline(heading)}</h2>')
        elif b.startswith('### '):
            parts.append('<h3>' + inline(b[4:]) + '</h3>')
        elif b.startswith('!['):
            name = re.fullmatch(r'!\[.*\]\(([\w.-]+\.svg)\)', b)[1]
            figure = (OUT / name).read_text(encoding='utf-8')
            parts.append('<figure><div class="plot">' + figure + '</div><figcaption>'
                         + f'<button type="button" aria-pressed="false">放大图 {n:02}</button>'
                         + '<a href="data:image/svg+xml;charset=utf-8,' + encode(figure)
                         + '" download="' + name + '">保存 SVG</a></figcaption></figure>')
        elif b.startswith('|'):
            parts.append(table(b))
        elif b.startswith('- '):
            parts.append('<ul>' + ''.join('<li>' + inline(s[2:]) + '</li>'
                                           for s in b.splitlines()) + '</ul>')
        elif b == '---':
            parts.append('</section><footer>')
        else:
            style = ' class="source"' if b.startswith(('出处　','复现细节　','Orion　')) else ''
            parts.append(f'<p{style}>{inline(b)}</p>')
    assert n == len(SUBJECTS)
    return '\n'.join(parts) + '</footer>'


def encode(text):
    from urllib.parse import quote
    return quote(text, safe='')


links = ''.join(f'<a href="#s{i}"><span>{i:02}</span>{title}</a>' for i, title in enumerate(SUBJECTS,1))
template = (HERE / 'reader.html').read_text(encoding='utf-8')
reader = template.replace('<!-- chapters -->', links).replace(
    '<!-- article -->', render((OUT / 'README.md').read_text(encoding='utf-8')))
(OUT / 'index.html').write_text(reader, encoding='utf-8')
print('Built 7 figures and docs/jepa/index.html')
