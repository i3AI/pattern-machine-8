from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"
def num(v):return f"{v['mean']:.4f}"
S=json.loads((BASE/'survival.json').read_text())
def records(i):
    c=cut(i);x,_,_=world(i);a=load(i)
    out=[]
    for l,h in zip(c,c[1:]):
        cases=[]
        for t in (l,(l+h)//2,h-1):
            p=t*L+np.array([0,63,64,510])
            cases.append(dict(t=int(t),order=a['at'][:,t].tolist(),move=a['flags'][:,t].sum(1).tolist(),
                 x=x[p,:4].tolist(),y=x[p+1,:4].tolist(),pred=a['examples'][:,t].tolist(),
                 loss=(a['loss'][:,t*M:t*M+M].sum(1)/(L-int(t+1==h))/x.shape[1]).tolist()))
        out.append(cases)
    return out
def plot(n):
    z=Z[n]['A late'];out=[f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="433" viewBox="0 0 520 433" role="img"><title>Mean prediction error and fraction of correct adjacencies, late first visit, {n} sites</title>
<rect width="520" height="433" rx="6" fill="#edf3f1"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="16">
<text x="15" y="29" font-weight="bold" font-size="19">{n} sites · first visit</text>
<text x="107" y="56">Error ↓</text><text x="310" y="56">Right neighbor ↑</text>''']
    for m,name in enumerate(NAMES):
        y=84+36*m
        a=z['loss'][m]['mean'];b=z['edge'][m]['mean']
        out.append(f'<text x="15" y="{y+5}">{name}</text>')
        for x,v,t,col in [(107,a/1.05,f'{a:.3f}','#b84425'),(310,b,f'{b:.1%}','#006e6a')]:
            out.append(f'<rect x="{x}" y="{y-8}" width="116" height="16" fill="#dae4e1"/><rect x="{x}" y="{y-8}" width="{v*116}" height="16" fill="{col}"/><text x="{x+178}" y="{y+5}" text-anchor="end">{t}</text>')
    return ''.join(out)+'</g></svg>'
def plot_bonds():
    z=S['64']['A correct']
    out=['''<svg xmlns="http://www.w3.org/2000/svg" width="850" height="244" viewBox="0 0 850 244" role="img"><title>Retention among new correct neighbors over the first visit at 64 sites</title>
<rect width="850" height="244" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38">
<text x="20" y="32" font-weight="bold" font-size="20">Correct pairs still together · 64 sites</text>''']
    for d,b in enumerate([1,4,16]):
        x=136+236*d
        out.append(f'<text x="{x}" y="65">{b} meeting{"s" if d else ""}</text>')
        for j,name in enumerate(['Outcome','Error','Rank','Lag']):
            y=92+j*40;c='#006e6a' if not j else '#b84425' if j==1 else '#557281'
            v=z[name]['rate'][d]
            if d==0:out.append(f'<text x="20" y="{y+6}">{name}</text>')
            out.append(f'<rect x="{x}" y="{y-8}" width="140" height="16" fill="#d8e5df"/><rect x="{x}" y="{y-8}" width="{140*v}" height="16" fill="{c}"/><text x="{x+203}" y="{y+6}" text-anchor="end">{v:.1%}</text>')
    return ''.join(out)+'</g></svg>'
def main():
    main=[];life=[];survive=[];growth=[];mechanism=[];release=[]
    for n in ('16','64'):
        z=Z[n];q=z['A late']
        for m,name in enumerate(NAMES):
            v=q['diff loss'][m]
            main.append([n,name,ci(q['loss'][m]),ci(v),v['wins'],num(dict(mean=v['median'])),f"{v['worst']:.4f} · {v['seed']}",ci(q['edge'][m]),ci(q['move'][m])])
        for window,r in z.items():
            for m,name in enumerate(NAMES):
                life.append([n,window,name,*[ci(r[key][m]) if key in r else '—' for key in ('loss','diff loss','bad','move','edge','diff edge')]])
        def cell(v,k=0,is_diff=False):
            a=v['difference' if is_diff else 'rate'][k]
            ci0=v['paired' if is_diff else 'ci']
            if a is None:return '—'
            return f"{a:.2%} [{ci0[0][k]:.2%}, {ci0[1][k]:.2%}]"
        for label in ['A correct','A other','B correct','B other']:
            for name,v in S[n][label].items():
                survive.append([n,label,name,v['total'][0],*[cell(v,d) for d in range(3)],cell(v,2,True),v['pairedUndefined']])
        for name,v in S[n]['release'].items():
            release.append([n,name,v['total'][0],cell(v),cell(v,1),v['undefined'],v['pairedUndefined']])
        for label,v in S[n]['probes'].items():
            mechanism.append([n,label,*[ci(v[z]) if v[z] else '—' for z in ['exact','outcome bias','error bias','outcome mae','error mae','mae saved','outcome agreement','error agreement','energy','tangent','energy absolute','tangent absolute','energy error','interaction','nonlinear']]])
    for m,name in enumerate(NAMES):
        growth.append([name,*[ci(Z['growth'][w]['diff loss'][m]) for w in ('A late','A matched','B late','Return early','Return late','Text whole','Ink whole')]])
    render(BASE,plot('64'),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(24)]),small=plot('16'),bonds=plot_bonds(),script=(BASE/'explore.js').read_text(),
        results=table(['Sites','Method','Error','Outcome saving','Wins','Median','Worst · world','Right neighbor','Swap fraction'],main),
        growth=table(['Method','Late A','Matched A','Late B','Early return','Late return','Text','Ink'],growth),
        live=table(['Sites','Window','Method','Error','Outcome saving','Wrong sign','Swap fraction','Right neighbor','Neighbor gap'],life),
        survival=table(['Sites','Bond','Method','Entries','1 meeting','4 meetings','16 meetings','16 · Outcome gain','Missing draws'],survive),
        release=table(['Sites','Method','Correct at end A','Start B','End B','Missing','Missing paired'],release),
        mechanism=table(['Sites','History','Exact','Outcome bias','Error bias','Outcome MAE','Error MAE','MAE saved','Outcome sign','Error sign','Energy','Tangent','Abs. energy','Abs. tangent','Energy MAE','Interaction','Nonlinear'],mechanism))
if __name__=='__main__':main()
