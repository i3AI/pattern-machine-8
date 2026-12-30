"""Shared offline report assembly. CSS, plots, measurements and JS travel together."""
from pathlib import Path
from string import Template
from html import escape
import json
from build_index import build

HERE=Path(__file__).resolve().parent


def table(head,rows):
    h=''.join(f'<th scope="col">{escape(str(k))}</th>' for k in head)
    body=''.join('<tr><th scope="row">'+escape(str(r[0]))+'</th>'+
                 ''.join('<td>'+escape(str(v))+'</td>' for v in r[1:])+'</tr>' for r in rows)
    return f'<div class="scroll"><table class="diagnostic"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


def bars(title,values,maximum=1,percent=False):
    h=72+len(values)*40
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 {h}" width="520" height="{h}" role="img">
<title>{escape(title)}</title><rect width="520" height="{h}" rx="7" fill="#f0f5f2"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38">
<text x="18" y="29" font-weight="bold" font-size="18">{escape(title)}</text>''']
    for i,(label,v,color) in enumerate(values):
        y=50+i*40
        val=f'{v:.1%}' if percent else f'{v:.3f}'
        out.append(f'''<text x="17" y="{y+16}">{escape(label)}</text>
<rect x="189" y="{y}" width="244" height="21" fill="#dce7e2"/>
<rect x="189" y="{y}" width="{244*v/maximum:.3f}" height="21" fill="{color}"/>
<text x="501" y="{y+16}" text-anchor="end">{val}</text>''')
    return ''.join(out)+'</g></svg>'


def render(base,thumb,payload,**fields):
    def compact(a):
        if isinstance(a,dict):return {k:compact(v) for k,v in a.items()}
        if isinstance(a,list):return list(map(compact,a))
        return round(a,6) if isinstance(a,float) else a
    data=json.dumps(compact(payload),allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    html=Template((base/'report.html.in').read_text()).substitute(
        css=(HERE/'notebook.css').read_text(),data=data,thumb=thumb,**fields)
    (base/'plots').mkdir(exist_ok=True)
    (base/'plots/thumb.svg').write_text(thumb)
    (base/'report.html').write_text(html)
    build()
