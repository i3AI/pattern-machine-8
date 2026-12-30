from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"
def num(v):return f"{v['mean']:.4f}"
def records(i):
    k,n=cfg(i);a=load(i);out=[]
    for j in range(6):
        q=probe_data(i,a,j);x,_=common(i,j);e=16%n
        errors=(a['listener'][0,j,PROBES+6-64,0]-q['target'][:,0])**2
        possible=np.flatnonzero(q['inform'][:,0])
        hi=possible[errors[possible].argmax()];lo=possible[errors[possible].argmin()]
        failed=possible[~q['hit'][0,possible,0]]
        pick=[possible[0],possible[-1],hi,lo,failed[0] if len(failed) else hi]
        cases=[]
        for b in pick:
            t=int(PROBES[b])
            cases.append(dict(t=t,fail=bool(len(failed)),x=x[t,[12,13,14]].tolist(),
                reading=float(x[t+6,e]),target=float(x[t+7,e]),forecast=a['listener'][:,j,t+6-64,0].tolist(),
                slope=a['cue'][:,j,b,0].tolist(),**{key:q[key][:,b,0].tolist() for key in ('cue','response','addr','z','answer')}))
        out.append(cases)
    traces=[]
    for j,(u,v) in enumerate([(512,1024),(1088,1856),(1920,2688)]):
        row=[]
        for block in (u,(u+v)//2,v-2):
            off=(block-[512,576,640][j])*64-[0,7,18][j]
            row.append(dict(block=block,start=off,
                strength=a['strength'][:4,off:off+64,0].tolist(),flags=a['rev'][:4,off:off+64,0].tolist()))
        traces.append(row)
    return dict(traces=traces,goal=int(goal(i)[0]),pi=int(polarity(i)[0]),cases=out,
        t=a['t'][0].tolist(),x=a['x'].tolist(),y=a['y'].tolist(),p=a['p'].tolist())
def plot(n):
    z=Z[n];out=[f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="325" viewBox="0 0 520 325" role="img"><title>Independent forecast error and late live goal success for {n} sensors</title>
<rect width="520" height="325" rx="6" fill="#edf3f1"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="16">
<text x="15" y="29" font-weight="bold" font-size="19">{n} sensors · first visit</text>
<text x="107" y="56">Test error ↓</text><text x="310" y="56">Live goal ↑</text>''']
    for m,name in enumerate(NAMES):
        y=84+39*m
        a=z['Check First']['far'][m]['mean'];b=z['First late']['success'][m]['mean']
        out.append(f'<text x="15" y="{y+5}">{name}</text>')
        for x,v,t,c in [(107,a/1.5,f'{a:.3f}','#b84425'),(310,b,f'{b:.1%}','#006e6a')]:
            out.append(f'<rect x="{x}" y="{y-8}" width="116" height="16" fill="#dae4e1"/><rect x="{x}" y="{y-8}" width="{v*116}" height="16" fill="{c}"/><text x="{x+178}" y="{y+5}" text-anchor="end">{t}</text>')
    return ''.join(out)+'</g></svg>'
def main():
    results=[];diff=[];growth=[];checks=[];reg=[];live=[];raw=[]
    for n in ('16','80'):
        z=Z[n];q=z['Check First'];r=z['First late']
        for m,name in enumerate(NAMES):
            results.append([n,name,ci(q['far'][m]),ci(r['success'][m]),ci(q['inform'][m]),num(q['source'][m])])
            if m:
                a=q['diff far'][m]
                diff.append([n,name,ci(a),a['wins'],round(a['median'],4),f"{a['worst']:.4f} · {a['seed']}",ci(r['diff success'][m]),ci(q['diff inform'][m]),ci(z['Check Return']['diff far'][m])])
            for v in VISITS:
                d=z['Check '+v]
                checks.append([n,v,name,*[num(d[h][m]) for h in ('far','far sign','short','all','address','source','inform','cue')]])
                w=z[v+' whole']
                raw.append([n,v,name,*[num(w[h][m]) for h in ('far','short','all','far sign','short sign','all sign')]])
                if v in ('First','Long','Return'):
                    if m<5:
                        def fine(a):return f"{a['mean']:.6f} [{a['lo']:.6f}, {a['hi']:.6f}]"
                        reg.append([n,v,name,*[num(w[h][m]) for h in ('bounded','saturated','reversal')],fine(w['lag'][m]),fine(w['overturn'][m])])
                    for window in ('early','late','whole'):
                        p=z[v+' '+window]
                        live.append([n,v,window,name,ci(p['success'][m]),*[num(p[key][m]) if m<5 else '—' for key in ('address','reversal')],*[num(p[h][m]) for h in ('command error','short','all')]])
    for m in range(1,6):
        growth.append([NAMES[m],*[ci(Z['growth'][w]['diff '+h][m]) for w,h in [('First late','success'),('Check First','far'),('Check First','inform'),('Check Return','inform')]]])
    render(BASE,plot('80'),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(24)]),small=plot('16'),script=(BASE/'explore.js').read_text(),
        results=table(['Sites','Method','Independent error','Live goal','Test cue','Test source'],results),
        differences=table(['Sites','Against Graded','Error saved','Wins','Median','Worst · world','Live change','Cue change','Return error saved'],diff),
        growth=table(['Against Graded','Live goal','Error saved','Cue','Cue on return'],growth),
        regulation=table(['Sites','Visit','Method','Strength','Saturated','Reversed','Lagged covariance','Correctness covariance'],reg),
        live=table(['Sites','Visit','Window','Method','Goal','Address','Reversed','Outcome error','Short','Population'],live),
        raw=table(['Sites','Visit','Method','Far','Short','All','Far miss','Short miss','All miss'],raw),
        checks=table(['Sites','After','Method','Far','Far miss','Short','All','Address','Source','Cue if different','Cue all'],checks))
if __name__=='__main__':main()
