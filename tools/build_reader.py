"""Build a local HTML reading edition from the published source tree.

Usage: python3 tools/build_reader.py Silin-reader.zip
Requires markdown-it-py==3.0.0 and beautifulsoup4==4.14.3.
Only named archive documents, figures and replay files are included.
"""
import argparse
from html import escape
from pathlib import Path
import posixpath
import re
from urllib.parse import quote, unquote, urlsplit
from zipfile import ZipInfo, ZipFile, ZIP_DEFLATED

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
WEB = 'https://github.com/micellince/silin-research'
TAG = 'main'
CSS = (ROOT / 'tools/offline.css').read_text(encoding='utf8')
PARSER = MarkdownIt('commonmark', {'html': True}).enable(['table', 'strikethrough'])

MAIN = 'README.md'
CATALOG = 'articles/README.md'
ORIGIN = 'articles/00-origin.md'
GUIDE = 'experiments/guide.md'
HELP = 'experiments/REPRODUCE.md'
FIGURES = 'docs/jepa/index.html'
COGNITION = 'docs/cognition/index.html'
DOT = 'experiments/research/39/Dot-World-39.html'
CHAPTERS = sorted(p.relative_to(ROOT).as_posix()
                  for p in (ROOT / 'articles').glob('*/*-*.md'))
SECTIONS = sorted(p.relative_to(ROOT).as_posix()
                  for p in (ROOT / 'articles').glob('*/README.md'))
ORDER = [MAIN, CATALOG, ORIGIN, *CHAPTERS, 'history/README.md', 'experiments/README.md', GUIDE, HELP]
SUPPORT = [f'experiments/research/{i}/README.md' for i in (22, *range(24, 40))]
SUPPORT += [f'experiments/research/35/{doc}.md' for doc in ('QUICK', 'EVIDENCE')]
SUPPORT += ['experiments/research/39/REPEAT.md']
SUPPORT += ['docs/cognition/README.md', 'experiments/research/44/README.md']
SUPPORT += [f'experiments/research/44/{file}.md'
            for file in ('PLAN', 'REVIEW-PLAN', 'LENGTH-PLAN', 'PROBE-PLAN')]
SUPPORT += [f'experiments/research/45/{file}.md'
            for file in ('README', 'PLAN', 'RECHECK-PLAN', 'LOOP-PLAN', 'PROTOCOL-PLAN', 'REPAIR-PLAN')]
SUPPORT += [item.relative_to(ROOT).as_posix() for i in range(46, 58)
            for item in sorted((ROOT / 'experiments' / 'research' / str(i)).glob('*.md'))]
SUPPORT += SECTIONS
ATTACH = ['research-index.json', 'experiments/research/24/Dot-World.html', 'experiments/research/28/index.html',
          'experiments/research/39/results/repeat-summary.json',
          'experiments/research/40/sources.csv', 'experiments/research/41/sources.csv',
          FIGURES, 'docs/route-44331.svg']
ATTACH += [COGNITION, 'docs/cognition/architecture.svg']
ATTACH += [f'experiments/research/{i}/Dot-World-{i}.html'
           for i in (25, 26, 27, 36, 37, 38, 39, 40)]
ATTACH += ['docs/jepa/' + name + '.svg' for name in (
    '01-agent', '02-jepa', '03-hierarchy', '04-masking', '05-action', '06-planning', '07-dot')]
PAGES = {src: ('index.html' if src == MAIN else src[:-3] + '.html') for src in ORDER + SUPPORT}
PAGES.update({src: src for src in ATTACH})
PAGES['docs/jepa/README.md'] = FIGURES


def local(src, dest):
    return posixpath.relpath(PAGES[dest], posixpath.dirname(PAGES[src]))


def rewrite(src, href):
    url = urlsplit(href)
    if url.scheme or url.netloc:
        if url.scheme not in ('http', 'https'):
            raise ValueError(f'Unsupported URL in {src}')
        raw = 'https://raw.githubusercontent.com/micellince/silin-research/main/'
        if href.startswith(raw) and href[len(raw):] in PAGES:
            return local(src, href[len(raw):])
        return href
    if not url.path:
        return href
    dest = posixpath.normpath(posixpath.join(posixpath.dirname(src), unquote(url.path)))
    if dest.startswith(('/', '../')) or not (ROOT / dest).exists():
        raise ValueError(f'{src}: {href}')
    fragment = '#' + url.fragment if url.fragment else ''
    if (ROOT / dest).is_dir() and dest + '/README.md' in PAGES:
        dest += '/README.md'
    if dest in PAGES:
        return local(src, dest) + fragment
    view = 'tree' if (ROOT / dest).is_dir() else 'blob'
    return f'{WEB}/{view}/{TAG}/{quote(dest)}{fragment}'


def article(src):
    doc = (ROOT / src).read_text(encoding='utf8')
    body = BeautifulSoup(PARSER.render(doc), 'html.parser')
    title = escape(body.h1.get_text(strip=True))
    if body.select('script,iframe,object,embed,link,form'):
        raise ValueError(f'Unexpected active content in {src}')
    for node in body.select('a[href],img[src]'):
        attr = 'src' if node.name == 'img' else 'href'
        node[attr] = rewrite(src, node[attr])
        if node[attr].startswith('http'):
            if attr == 'src':
                raise ValueError(f'Non-local resource in {src}')
            node['data-web'] = ''
            node['rel'] = 'noreferrer'
        if node.name == 'img' and node.find_parent('p'):
            node.find_parent('p')['class'] = 'art'
        if node.name == 'a' and node.get('href', '').endswith('.html'):
            if node.get_text(strip=True).startswith('下载'):
                node.string = node.get_text().replace('下载', '打开', 1)
    for t in body.select('table'):
        columns = len(t.select('thead th'))
        t['class'] = 'wide' if columns >= 5 else 'words'
        if columns in (2, 3) and (src in (MAIN, GUIDE, HELP, 'history/README.md')
                                  or src.startswith('articles/')):
            # Preserve row and column names when a prose table stacks on small screens.
            labels = [th.get_text(strip=True) for th in t.select('thead th')]
            t['class'] += ' stacked'
            for row in t.select('tbody tr'):
                for td, label in zip(row.find_all('td', recursive=False), labels):
                    td['data-label'] = label
        shell = body.new_tag('div', attrs={'class': 'scroller', 'tabindex': '0',
                                          'role': 'region', 'aria-label': '数据表，可横向滚动'})
        t.wrap(shell)
    badge = '研究记录　 /　01–57'
    if src == MAIN:
        badge = 'ORION　 /　研究记录　01–57'
        links = body.h1.find_next_siblings('p', limit=2)[-1]
        links.clear()
        for key, label in ((ORIGIN, '读项目来路'), (CATALOG, '全部文章'), (DOT, '看双路回放'), (COGNITION, '看架构图')):
            item = body.new_tag('a', href=local(src, key))
            item.string = label
            strong = body.new_tag('strong')
            strong.append(item)
            links.append(strong)
    elif src == ORIGIN:
        badge = '起点　 /　研究路线回顾'
    elif src == CATALOG or src in SECTIONS:
        badge = '目录　 /　研究记录'
    elif src in SUPPORT or src == HELP:
        badge = '附录　 /　实验方法与复核'
    elif src in CHAPTERS:
        ident = Path(src).name.split('-', 1)[0]
        kind = ('架构提案' if ident == '43' else '待验证假说' if ident == '42'
                else '文献与源码调研' if ident in ('40', '41')
                else '合成实验' if ident >= '24' else '早期研究公开整理')
        badge = f'{ident}　 /　{kind}'
    nav = ''.join(f'<a href="{local(src, key)}">{label}</a>' for key, label in (
        (ORIGIN, '来路'), (CATALOG, '目录'), (FIGURES, '图解'), (DOT, '回放'), (HELP, '复核')))
    next_page = ORDER[ORDER.index(src) + 1] if src in ORDER[:-1] else GUIDE
    next_name = (ROOT / next_page).read_text(encoding='utf8').splitlines()[0].lstrip('# ')
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file: data:; style-src 'unsafe-inline'; base-uri 'none'">
<title>{title} · Silin</title><style>{CSS}</style></head>
<body id="{'cover' if src == MAIN else 'reading'}">
<header class="mast"><a class="mark" href="{local(src, MAIN)}">Silin Research</a>
<nav aria-label="主要入口">{nav}</nav></header>
<main><div id="chapter">{badge}</div><article>{body}</article></main>
<footer><span>Orion　·　↗ 需联网　·　<a href="#chapter">回到页首</a></span>
<a href="{local(src, next_page)}">{escape(next_name)} →</a></footer>
</body></html>'''.encode('utf8')


def assets(src):
    if src == 'experiments/research/40/Dot-World-40.html':
        # This page also links to neighboring papers. Use offline equivalents.
        html = (ROOT / src).read_text(encoding='utf8')
        html = re.sub(r'href="([^"]+)"', lambda m: 'href="' + rewrite(src, m[1]) + '"', html)
        return html.encode('utf8')
    return (ROOT / src).read_bytes()


def build(output):
    paths = set()
    with ZipFile(output, 'w') as archive:
        for src in sorted(ORDER + SUPPORT + ATTACH):
            name = PAGES[src]
            if name in paths:
                raise ValueError(f'Duplicate {name}')
            paths.add(name)
            info = ZipInfo('Silin-reader/' + name, (2026, 12, 29, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, assets(src) if src in ATTACH else article(src),
                             compress_type=ZIP_DEFLATED, compresslevel=9)
    print(f'{len(paths)} files, {output.stat().st_size:,} bytes')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    build(cli.parse_args().output)
