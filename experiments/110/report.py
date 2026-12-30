from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
D=json.loads((BASE/'diagnosis.json').read_text())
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
    return dict(goal=int(goal(i)[0]),pi=int(polarity(i)[0]),cases=out,
        t=a['t'][0].tolist(),x=a['x'].tolist(),y=a['y'].tolist(),p=a['p'].tolist())
def plot(n):
    z=Z[n]
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="300" viewBox="0 0 520 300" role="img">
<title>Prediction error on the live stream and independent readings at {n} sites</title>
<rect width="520" height="300" rx="6" fill="#edf3f1"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="16">
<text x="16" y="28" font-weight="bold" font-size="19">{n} sites · listener error</text>
<circle cx="24" cy="54" r="5.5" fill="#006e6a"/><text x="36" y="60">Live</text>
<circle cx="100" cy="54" r="5.5" fill="#b84425"/><text x="112" y="60">Independent</text>
<text x="340" y="60">Live</text><text x="421" y="60">Test</text>''']
    for tick in [0,.5,1,1.5]:
        x=106+140*tick
        out.append(f'<path stroke="#c4d2cd" d="M{x} 73V267"/><text x="{x}" y="288" text-anchor="middle">{tick}</text>')
    for m,name in enumerate(NAMES):
        y=90+40*m
        u=z['First late']['command error'][m]['mean'];v=z['Check First']['far'][m]['mean']
        out.append(f'<text x="15" y="{y+5}">{name}</text><path stroke="#809592" d="M{106+140*u} {y-6}L{106+140*v} {y+6}"/>')
        for a,b,c,h in [(u,-6,'#006e6a',381),(v,6,'#b84425',465)]:
            out.append(f'<circle cx="{106+140*a}" cy="{y+b}" r="5" fill="{c}"/><text x="{h}" y="{y+5}" fill="{c}" text-anchor="end">{a:.3f}</text>')
    return ''.join(out)+'</g></svg>'
def main():
    results=[];diff=[];growth=[];checks=[];diag=[];live=[];seed=[];raw=[]
    for n in ('16','80'):
        z=Z[n];q=z['Check First'];r=z['First late']
        for m,name in enumerate(NAMES):
            results.append([n,name,ci(r['success'][m]),ci(q['far'][m]),ci(q['inform'][m]),num(q['source'][m])])
            if m:
                a=q['diff inform'][m]
                diff.append([n,name,ci(a),a['wins'],round(a['median'],4),f"{a['worst']:.4f} · {a['seed']}",ci(q['diff far'][m]),ci(r['diff success'][m]),ci(z['Check Return']['diff inform'][m])])
            for v in VISITS:
                d=z['Check '+v]
                checks.append([n,v,name,*[num(d[h][m]) for h in ('far','far sign','aligned','opposed','short','all','address','source','inform','cue')]])
                if v in D[n]:
                    row=D[n][v]
                    diag.append([n,v,name,*[num(row[h][m]) for h in ('offset','response','target','cov','centered','best','reverse')],num(row['conditional'][m]) if v!='Practice' and m<4 else '—'])
                w=z[v+' whole']
                raw.append([n,v,name,*[num(w[h][m]) for h in ('far','short','all','far sign','short sign','all sign')]])
                if v in ('First','Long','Return'):
                    for window in ('early','late','whole'):
                        p=z[v+' '+window]
                        live.append([n,v,window,name,ci(p['success'][m]),num(p['address'][m]) if m<4 else '—',*[num(p[h][m]) for h in ('command error','command miss','short','all')]])
        for k in range(12):
            seed.append([n,k,*[round(w[label][m]['values'][k],4) for w,label,m in [(r,'success',0),(q,'inform',0),(q,'inform',4),(q,'far',0),(q,'far',4)]]])
    for m in range(1,5):
        growth.append([NAMES[m],*[ci(Z['growth'][w]['diff '+h][m]) for w,h in [('First late','success'),('Check First','far'),('Check First','inform'),('Check Return','inform')]]])
    render(BASE,plot('80'),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(24)]),small=plot('16'),script=(BASE/'explore.js').read_text(),
        results=table(['Sites','Method','Live goal','Test error','Cue goal · informative','Source goal'],results),
        differences=table(['Sites','Against Fixed','Cue change','Wins','Median','Worst · world','Test error change','Live goal change','Cue change on return'],diff),
        growth=table(['Against Fixed','Live goal','Test error','Cue goal','Cue on return'],growth),
        worlds=table(['Sites','World','Fixed live','Fixed cue','Passive cue','Fixed error','Passive error'],seed),
        diag=table(['Sites','After','Method','Offset²','Forecast var','Target var','Covariance','Centered error','Best affine','Reversed','Sign given address'],diag),
        live=table(['Sites','Visit','Window','Method','Goal','Address','Outcome error','Miss','Short','Population'],live),
        raw=table(['Sites','Visit','Method','Far','Short','All','Far miss','Short miss','All miss'],raw),
        checks=table(['Sites','After','Method','Far','Far miss','Aligned','Opposed','Short','All','Address','Source','Cue if different','Cue all'],checks))
if __name__=='__main__':main()
