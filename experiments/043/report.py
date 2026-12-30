from score import *
from reports.notebook import table,render
r=json.loads((BASE/'summary.json').read_text())
records=json.loads((BASE/'examples.json').read_text())
def p(c,n,phase='changed'):
    return r[c][str(n)]['phase'][phase]
def pct(x):
    return f'{x:.1%}'
def ci(x):
    return f'{100*x[0]:+.2f} [{100*x[1]:+.2f}, {100*x[2]:+.2f}]'
def contrast(c):
    s=f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="303" viewBox="0 0 520 303" role="img"><title>Ask minus Draw after remapping on {c}</title>
<rect width="520" height="303" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="15">
<text x="17" y="29" font-weight="bold" font-size="20">{c} · benefit of asking a peer</text>
<text x="17" y="54">Extra error saved after remapping · percentage points</text>'''
    x=lambda v:201+3800*v
    for j in range(-2,7,2):
        col='#708885' if j==0 else '#c7d3ce'
        s+=f'<path d="M{x(j/100)} 72V245" stroke="{col}"/><text x="{x(j/100)}" y="265" text-anchor="middle">{j:+d}</text>'
    for i,n in enumerate([12,72,'Increase']):
        a,b,h=(p(c,n)['differences'][0] if i<2 else r[c]['interaction']['changed'][0])[:3]
        y=104+57*i
        col=['#617483','#006e6a','#b84425'][i]
        label=f'{n} units' if i<2 else n
        s+=f'<text x="15" y="{y+5}">{label}</text><path d="M{x(b)} {y}H{x(h)}m0 -7v14M{x(b)} {y-7}v14" fill="none" stroke="{col}" stroke-width="3"/><circle cx="{x(a)}" cy="{y}" r="7" fill="{col}"/><text x="501" y="{y+5}" font-weight="bold" text-anchor="end">{100*a:+.2f}</text>'
    return s+'''<text x="17" y="289" font-size="13">Mean and 95% paired interval across 20 seeds</text></g></svg>'''

def trace(c):
    s=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 274" role="img"><title>{c} savings across 160 blocks at 72 units</title><g fill="#122e38" font-size="15" font-family="Helvetica,Arial,sans-serif">
<text x="8" y="22" font-weight="bold">{c} · error saved over private history</text><rect x="544" width="160" y="40" height="196" fill="#f5e7de"/><text x="624" y="22" text-anchor="middle">Remapped</text>'''
    for j in range(0,161,32):
        s+=f'<text x="{64+5*j}" y="258" text-anchor="middle">{j}</text>'
    for j in [-.4,-.2,0,.2,.4,.6]:
        y=166-170*j
        stroke='#92a3a6' if not j else '#d5deda'
        s+=f'<text x="54" y="{y+5}" text-anchor="end">{j:.0%}</text><path d="M64 {y}H864" stroke="{stroke}"/>'
    for j,col in [(3,'#4355a0'),(4,'#808b87'),(0,'#b84425'),(1,'#006e6a')]:
        pts=' '.join(f'{66.5+i*5},{166-170*v:.2f}' for i,v in enumerate(r[c]['72']['curves'][j]))
        s+=f'<polyline fill="none" points="{pts}" stroke="{col}" stroke-width="2"/>'
    return s+'</g></svg>'

overview=table(['World','Units','Ask less Draw','Wins','Median','Worst (seed)','Ask less Shuffle','Ask less Full'],
    [[c,n,ci(d[0]),d[0][3],f'{100*d[0][4]:+.2f}',f'{100*d[0][5]:+.2f} ({d[0][6]})',ci(d[1]),ci(d[3])]
    for c in CASES for n in SIZES for d in [p(c,n)['differences']]])
periods=table(['World','Units','Phase','Blocks',*METHODS,'Ask less Full (points)'],
    [[c,n,label,f'{b}–{e-1}',*[pct(z[0]) for z in d['summary']],ci(d['differences'][3])]
     for c in CASES for n in SIZES for label,(b,e) in PHASES.items() for d in [p(c,n,label)]])
contacts=table(['World','Method','Used suggestion','Same ring at offer times','Same ring across trials','Neighbors heard'],
    [[c,m,pct(d['accept'][i][0]) if i in [1,2] else '—',*[pct(d[k][i][0]) for k in ('offeredSame','same','near')]]
     for c in CASES for d in [p(c,72)] for i,m in enumerate(METHODS[:4])])
seedrows=table(['World','Seed','Units',*METHODS,'Ask less Draw (points)'],
    [[c,s,n,*[pct(v) for v in row],f'{100*(row[1]-row[0]):+.2f}']
     for c in CASES for n in SIZES for s,row in zip(SEEDS,p(c,n)['values'])])
render(BASE,contrast('Springs'),dict(records=records,names=METHODS),second=contrast('Traffic'),
    springs=trace('Springs'),traffic=trace('Traffic'),contacts=contacts,overview=overview,periods=periods,seedrows=seedrows)
