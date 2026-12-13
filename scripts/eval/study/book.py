"""Small HTML book builder. Embed the plots, link the companion viewers, and inventory evidence."""
from base64 import b64encode
import csv
from dataclasses import dataclass
from hashlib import sha256
from html import escape
import io
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
LOGO = '''<svg class="logo" role="img" aria-label="路径" viewBox="0 0 30 30">
<rect fill="#143737" width="30" height="30" rx="7"/>
<path stroke="#99dfc7" stroke-width="2" fill="none" d="M8 21V8H22V20"/>
<circle fill="white" cx="8" cy="21" r="3.1"/><circle fill="#ffab80" cx="22" cy="20" r="3.1"/></svg>'''
VIEWS = (('learning', '训练曲线'), ('benchmark', '切分评测'), ('segmenter', '试用模型'), ('navigation', '导航回放'))


def digest(raw):
    return sha256(raw).hexdigest()


def esc(x):
    return escape(str(x), quote=True)


def table(columns, rows, *, high=(), cut=(), compact=False):
    if not rows or not columns:
        raise ValueError('Empty data table')
    header = ''.join(f'<th scope="col">{esc(c)}</th>' for c in columns)
    html = ['<div class="wrap" tabindex="0" role="region" aria-label="数据表，可横向滚动">',
            '<table'+(' class="compact"' if compact else '')+'><thead><tr>'+header+'</tr></thead><tbody>']
    for i, row in enumerate(rows):
        if len(row) != len(columns) or not all(v is not None for v in row):
            raise ValueError('Unaligned cells or unknown value')
        style = ('on' if i in high else '')+(' cut' if i in cut else '')
        cells = ''.join(f'<td>{esc(c)}</td>' for c in row[1:])
        html.append(f'<tr class="{style.strip()}"><th scope="row">{esc(row[0])}</th>{cells}</tr>')
    return ''.join(html)+'</tbody></table></div>'


def strip(items):
    out = []
    for title, value, foot in items:
        out.append(f'<div><b>{esc(title)}</b><strong>{esc(value)}</strong><small>{esc(foot)}</small></div>')
    return '<div class="strip">'+''.join(out)+'</div>'


def callout(label, text, *, warn=False):
    style = 'readout warn' if warn else 'readout'
    return f'<div class="{style}"><b>{esc(label)}</b>{esc(text)}</div>'


def local(key, label, fragment=''):
    if key not in dict(VIEWS) or fragment and not re.fullmatch(r'#[a-z0-9_&=/.%A-Z-]+', fragment):
        raise ValueError('Unrecognized viewer')
    return f'<a data-local href="{key}.html{esc(fragment)}">{esc(label)}</a>'


def links(*keys):
    return '<div class="anchors">'+''.join(local(k, dict(VIEWS)[k]+' ↗') for k in keys)+'</div>'


def pct(x):
    return f'{x*100:.2f}%'


def ci(x, scale=100, digits=2):
    if len(x) != 2 or x[0] > x[1]:
        raise ValueError('Invalid interval')
    return ('['+', '.join(f'{n*scale:+.{digits}f}' for n in x)+']').replace('-', '−')


@dataclass(frozen=True)
class Page:
    key: str
    category: str
    short: str
    title: str
    lead: str
    body: str
    foot: str


class Book:
    def __init__(self, root):
        self.root = Path(root)
        self.pages = []
        self.sources = {}
        self.figures = {}

    def read(self, name):
        path = (self.root/name).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError('Expected a local result')
        raw = path.read_bytes()
        h = digest(raw)
        if self.sources.setdefault(name, h) != h:
            raise ValueError(f'Input changed during export: {name}')
        return raw

    def get(self, name):
        return json.loads(self.read(name))

    def rows(self, stem):
        return list(csv.DictReader(io.StringIO(self.read('exhibits/figures/fig_'+stem+'.csv').decode())))

    def fig(self, name, title, caption):
        if name in self.figures or not self.rows(name):
            raise ValueError(f'Missing series or duplicate figure: {name}')
        label = f'图 {len(self.figures)+1:02d}'
        self.figures[name] = label
        svg = self.read('exhibits/figures/fig_'+name+'.svg')
        if b'<svg' not in svg or re.search(rb'<script|href=["\'](?:https?:|file:|//)', svg, re.I):
            raise ValueError('Unexpected external reference in SVG')
        url = 'data:image/svg+xml;base64,'+b64encode(svg).decode('ascii')
        return (f'<figure><div class="plot" tabindex="0"><img alt="{esc(title)}" src="{url}"></div><figcaption>'
                f'<span>{label}　{esc(title)}</span>{esc(caption)}</figcaption></figure>')

    def add(self, *args):
        page = Page(*args)
        if not re.fullmatch('[a-z0-9-]+', page.key) or any(p.key == page.key for p in self.pages):
            raise ValueError('Invalid or duplicate chapter')
        self.pages.append(page)

    def html(self, name, views=()):
        pages = self.pages
        if not pages:
            raise ValueError('No pages')
        toc = '<div class="contents">'+''.join(
            f'<a href="#{p.key}"><b>{n:02d}</b>{esc(p.short)}</a>'
            for n, p in enumerate(pages, 1) if p.key != 'overview')+'</div>'
        styles = (HERE/'layout.css').read_text()
        nav = f'<a href="#{pages[0].key}">DualVLN　研究报告</a>'
        nav += ''.join(local(k, dict(VIEWS)[k]) for k in views)
        parts = ['<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8">',
                 '<meta name="viewport" content="width=device-width, initial-scale=1">',
                 '<meta name="referrer" content="no-referrer">',
                 '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
                 'img-src data:; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">',
                 f'<title>{esc(name)}</title><style>{styles}</style></head><body>',
                 f'<nav aria-label="配套页面">{nav}</nav>']
        for i, p in enumerate(pages, 1):
            tag = 'h1' if i == 1 else 'h2'
            ref = f'<a href="#{pages[0].key}">返回目录</a>' if i > 1 and pages[0].key == 'overview' else ''
            parts.append(f'''<article id="{p.key}" aria-labelledby="{p.key}-heading">
<header>{LOGO}<span class="mark">INTERNNAV　/　DUALVLN</span><span>{esc(p.category)}</span>{ref}</header>
<main><{tag} id="{p.key}-heading">{esc(p.title)}</{tag}>
<p class="lead">{esc(p.lead)}</p>{p.body.replace('<!--contents-->', toc)}</main>
<footer><span>{esc(p.foot)}</span><span class="number">{i:02d} / {len(pages):02d}</span></footer></article>''')
        return ''.join(parts)+'</body></html>'

    def save(self, path, title, views=()):
        raw = self.html(title, views).encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        info = dict(title=title, pages=[dict(key=p.key, title=p.title, chapter=p.short) for p in self.pages],
                    bytes=len(raw), sha256=digest(raw), sources=self.sources, figures=self.figures,
                    code={f.name: digest(f.read_bytes()) for f in sorted(HERE.iterdir())
                          if f.suffix in ('.py', '.css')})
        path.with_suffix('.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')
        print(path.name, len(self.pages), 'pages', len(self.figures), 'figures', len(raw), digest(raw))
