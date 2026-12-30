from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
def ci(a):
    return f"{a['mean']:.5f} [{a['lo']:.5f}, {a['hi']:.5f}]"
def num(a):return f"{a['mean']:.5f}"
def records(i):
    k,n=cfg(i);a=load(i)
    v={key:a[key].tolist() for key in ('x','p','y','t','muted')}
    for key in ['past','predicted','actual']:
        v[key]=[p['values'][k]*1e6 for p in Z[str(n)]['Proposal'][key]]
    return v
def plot(n):
    # Paired differences in thousandths.
    t=Z[n]['Primary']['loss gain far']
    x=lambda v:215+v*17500
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="322" viewBox="0 0 520 322" role="img">
<title>Listener error saved by Joint · {n} sensors</title>
<rect width="520" height="322" rx="6" fill="#edf3f1"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="16">
<text x="15" y="29" font-weight="bold" font-size="19">Joint savings · {n} sensors</text>
<text x="15" y="54">Comparator</text><text x="416" y="54" text-anchor="end">Joint better →</text>
<path d="M215 62V279" stroke="#789594" stroke-width="1.5"/>''']
    for m,a in enumerate(t[1:],1):
        y=80+(m-1)*37
        color='#006e6a' if a['lo']>0 else '#b84425' if a['hi']<0 else '#51666a'
        assert x(a['lo'])>93 and x(a['hi'])<468
        out.append(f"""<text x="15" y="{y+5}">{NAMES[m]}</text><g stroke="{color}" stroke-width="2.5">
<path d="M{x(a['lo'])} {y}H{x(a['hi'])}"/><circle cx="{x(a['mean'])}" cy="{y}" r="4" fill="{color}"/></g>""")
    for i in [-5,0,5,10,15]:
        out.append(f'<text x="{x(.001*i)}" y="304" text-anchor="middle">{i}</text>')
    return ''.join(out)+'</g></svg>'
def main():
    scores=[];contrasts=[];cases=[];muted=[];visits=[];growth=[]
    for n in ('16','80'):
        z=Z[n]
        for m,name in enumerate(NAMES):
            r=z['Primary']
            scores.append([n,name,ci(r['loss far'][m]),*[num(r[v][m]) for v in ('loss short','loss all','wrong far','wrong short')]])
            if m:
                a=r['loss gain far'][m]
                contrasts.append([n,name,ci(a),a['wins'],round(a['median'],5),f"{a['worst']:.5f} · {a['seed']}",ci(r['loss gain joint'][m]),ci(z['Return early']['loss gain joint'][m])])
            if m<4:
                d=z['Proposal']
                cases.append([n,name,*[round(d[v][m]['mean']*1e6,2) for v in ('past','predicted','actual')],*[d[v][m]['wins'] for v in ('pastMatch','freshMatch')],num(d['movement'][m])])
            for w in ('Primary','Long late','Return late'):
                if m!=5:muted.append([n,w,name,num(z[w]['energy'][m]),ci(z[w]['mute loss far'][m]),ci(z[w]['mute loss short'][m])])
            visits.append([n,name,*[num(z[w]['loss far'][m]) for w in ('Fresh','Long late','Return early','Return late')],ci(z['Ink']['loss gain all'][m]),ci(z['Lifetime']['loss gain all'][m])])
    for m in range(1,7):
        growth.append([NAMES[m],ci(Z['growth']['Primary']['loss gain far'][m]),ci(Z['growth']['Return early']['loss gain joint'][m])])
    render(BASE,plot('80'),dict(names=NAMES,runs=[records(i) for i in range(24)]),small=plot('16'),script=(BASE/'explore.js').read_text(),
        scores=table(['Sites','Method','Listener','Short','All','Listener miss','Short miss'],scores),
        contrasts=table(['Sites','Against','Listener savings','Wins','Median','Worst · world','Both skills','Both on return'],contrasts),
        growth=table(['Against','Listener','Both on return'],growth),
        cases=table(['Sites','Method','Earlier','Same block','Actual','Earlier hits','Same hits','Change'],cases),
        muted=table(['Sites','Window','Method','Power','Muted − live listener','Muted − live short'],muted),
        visits=table(['Sites','Method','Block one','Long late','Return early','Return late','Ink savings','Lifetime savings'],visits))
if __name__=='__main__':main()
