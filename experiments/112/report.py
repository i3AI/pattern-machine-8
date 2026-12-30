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
    z=Z[n]['A late'];out=[f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="395" viewBox="0 0 520 395" role="img"><title>Mean prediction error and fraction of correct adjacencies, late first visit, {n} sites</title>
<rect width="520" height="395" rx="6" fill="#edf3f1"/>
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
def main():
    main=[];life=[];survive=[];growth=[]
    for n in ('16','64'):
        z=Z[n];q=z['A late']
        for m,name in enumerate(NAMES):
            v=q['diff loss'][m]
            main.append([n,name,ci(q['loss'][m]),ci(v),v['wins'],num(dict(mean=v['median'])),f"{v['worst']:.4f} · {v['seed']}",ci(q['edge'][m]),ci(q['move'][m])])
        for window,r in z.items():
            for m,name in enumerate(NAMES):
                life.append([n,window,name,*[ci(r[key][m]) if key in r else '—' for key in ('loss','diff loss','bad','move','edge','diff edge')]])
        for name,v in S[n].items():
            for j,label in enumerate(['Correct','Other']):
                survive.append([n,name,label,v['total'][j][0],*[f"{a:.2%} [{v['ci'][0][j][d]:.2%}, {v['ci'][1][j][d]:.2%}]" for d,a in enumerate(v['rate'][j])]])
    for m,name in enumerate(NAMES):
        growth.append([name,*[ci(Z['growth'][w]['diff loss'][m]) for w in ('A late','A matched','B late','Return early','Return late','Text whole','Ink whole')]])
    render(BASE,plot('64'),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(24)]),small=plot('16'),script=(BASE/'explore.js').read_text(),
        results=table(['Sites','Method','Error','Both saving','Wins','Median','Worst · world','Right neighbor','Swap fraction'],main),
        growth=table(['Method','Late A','Matched A','Late B','Early return','Late return','Text','Ink'],growth),
        live=table(['Sites','Window','Method','Error','Both saving','Wrong sign','Swap fraction','Right neighbor','Neighbor gap'],life),
        survival=table(['Sites','Method','Bond','Entries','1 meeting','4 meetings','16 meetings'],survive))
if __name__=='__main__':main()
