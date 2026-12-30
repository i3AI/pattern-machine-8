"""Build the standalone 002 report, its thumbnail and the project index."""
import json
from string import Template
from statistics import mean

from score import BASE, SEEDS, NAMES, WORLDS, read, metrics
from diagnostic_scores import extra
from build_index import build

LABELS = {**NAMES, 'margin':'Switch margin', 'forced':'Upper input supplied'}
START = 44*1024+317


def groups(world):
    return {**primary[world]['groups'],**diagnostics[world]}


def table(world, keys):
    body = []
    for a in keys:
        r = groups(world)[a]
        body.append(f"""<tr><th scope="row">{LABELS[a]}</th><td>{r['motion']:.3f}</td>
<td>{r['outage']:.1%}</td><td>{r['longest']:,.0f}</td><td>{r['after_turn']:.3f}</td>
<td>{r['all']:.3f}</td><td>{round(r['passed']*20)}/20</td></tr>""")
    return """<div class="scroll"><table class="diagnostic"><thead><tr><th>Method</th><th>Motion</th>
<th>Bad windows</th><th>Longest (ticks)</th><th>After turns</th><th>Full stream</th>
<th>Passed</th></tr></thead><tbody>"""+''.join(body)+'</tbody></table></div>'


def retention():
    rows = []
    for w in WORLDS:
        for k,r in groups(w).items():
            rows.append(f"""<tr><th>{WORLDS[w]}</th><td>{LABELS[k]}</td><td>{r['pre']:.3f}</td>
<td>{r['upper']:.1%}</td><td>{round(r['steady']*20)}/20</td><td>{round(r['transitions']*20)}/20</td></tr>""")
    return ''.join(rows)


def thumbnail():
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 258" width="500" height="258" role="img">
<title>Mean error during joint rotation. The dashed line marks 0.35. Only the exploratory switch margin here falls below that mean.</title>
<rect width="500" height="258" fill="#f4f8f6" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#122e38">
<text x="17" y="28" font-size="17" font-weight="bold">Error during rotation · lower is better</text>''']
    for i,k in enumerate(['anchor','routing','local','feedback','margin']):
        v = groups('drift')[k]['motion']
        y = 48+36*i
        color = '#b84425' if k=='margin' else '#006e6a' if i>=2 else '#6f898d'
        label = ('Switch margin*' if k=='margin' else LABELS[k])
        svg.append(f'''<text x="17" y="{y+15}">{label}</text><rect x="178" y="{y}" width="{v*185:.2f}" height="19" fill="{color}"/><text x="{186+v*185:.2f}" y="{y+15}">{v:.3f}</text>''')
    svg.append('''<path d="M242.75 38V220" stroke="white" stroke-width="3"/><path d="M242.75 38V220" stroke="#122e38" stroke-dasharray="4 3" stroke-width="1.6"/>
<text x="17" y="242" font-size="14" fill="#51666a">* Exploratory</text><text x="203" y="242" font-size="14">0.35 target</text></g></svg>''')
    return ''.join(svg)


def pack():
    payload = {}
    association = {}
    for w in WORLDS:
        payload[w] = {}
        counts = [0,0,0,0]
        for s in SEEDS:
            data = read(s,w)
            data['arms'].update(extra(s,w))
            oracle = read(s,'oracle')
            # Near a turn if the turn lies in the previous 24 ticks, in the
            # window itself, or in the next 12 ticks covered by forecasts.
            near = [any(t-24 <= turn < t+64+12 for turn in data['turns'])
                    for t in range(START,START+16384,64)]
            for flag,err in zip(near,data['arms']['margin']['chunks']):
                counts[2*int(flag)+int(err>.35)] += 1
            records = {}
            for key,r in data['arms'].items():
                records[key] = {k:r[k] for k in ['chunks','pred','future','codes']}
                records[key]['passed'] = metrics(r)['passed']
                # Store flags before display rounding.
                records[key]['bad'] = ''.join('1' if v>.35 else '0' for v in r['chunks'])
            payload[w][s] = dict(arms=records,sensors=data['sensors'],targets=data['targets'],
                                  turns=[t-START for t in data['turns']],
                                  exact={a:row['examples'] for a,row in oracle.items()})
        good,bad,good_turn,bad_turn = counts
        association[w]=dict(far=bad/(good+bad),near=bad_turn/(good_turn+bad_turn),
                            share=bad_turn/(bad_turn+bad),counts=counts)
        for k in LABELS:
            actual = mean(mean(d['arms'][k]['chunks']) for d in payload[w].values())
            assert abs(actual-groups(w)[k]['motion'])<1e-10
    (BASE/'turn_windows.json').write_text(json.dumps(association,indent=2)+'\n')
    return dict(names=LABELS,streams=payload)


def shorten(o):
    if isinstance(o,dict):
        return {k:shorten(v) for k,v in o.items()}
    if isinstance(o,list):
        return list(map(shorten,o))
    return round(o,6) if isinstance(o,float) else o


if __name__=='__main__':
    primary = json.loads((BASE/'summary.json').read_text())
    diagnostics = json.loads((BASE/'diagnostic_summary.json').read_text())
    payload = json.dumps(shorten(pack()),separators=(',',':'),allow_nan=False)
    assert all(len(primary[w]['groups'][k]['failures'])==20 for w in WORLDS for k in NAMES)
    assert all(len(diagnostics[w]['margin']['failures'])==19 for w in WORLDS)
    content = Template((BASE/'report.html.in').read_text()).substitute(
        joint=table('drift',NAMES),reverse=table('reverse',NAMES),
        diag=table('drift',['margin','forced']),revdiag=table('reverse',['margin','forced']),
        retention=retention(),data=payload)
    (BASE/'plots').mkdir(exist_ok=True)
    (BASE/'plots/thumb.svg').write_text(thumbnail())
    (BASE/'report.html').write_text(content)
    build()
