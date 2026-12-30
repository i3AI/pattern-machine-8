from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.5f} [{v['lo']:.5f}, {v['hi']:.5f}]"
sizes=['16','32','128']
def records(i):
    a=load(i);t=a['time'];n=cfg(i)[1];curve=[]
    for lo,hi in zip(cut(i),cut(i)[1:]):
        cost=a['totals'][:,lo//32:hi//32,:,1]
        curve.append((cost.reshape(10,-1,16,3).sum((2,3))/(512*n/2)).tolist())
    ids=np.r_[:4,n//2:n//2+4]
    return dict(kind=a['kind'][ids[::4]//4].tolist(),curve=curve,t=t.tolist(),ids=ids.tolist(),
        y=a['target'][:,ids].tolist(),coin=a['coin'][:,ids[::2]//2].tolist(),
        samples=a['samples'][:,:,:6,ids].tolist())
def plot(title,visit,base,step,marginal=False):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[1,4,5]
    names=[NAMES[j] for j in models]
    colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
    for j,m in enumerate(models):
        x=16+(154)*j
        out.append(f'<rect x="{x}" y="46" width="11" height="11" fill="{colors[models.index(m)]}"/><text x="{x+15}" y="57">{names[j]}</text>')
    y=lambda v:306-(v-base)*42/step
    for j in range(6):
        v=round(base+j*step,8) or 0.;h=y(v);color='#122e38' if v==0 else '#d3dedb'
        out.append(f'<path d="M62 {h}H502" stroke="{color}"/><text x="51" y="{h+5}" text-anchor="end">{v:g}</text>')
    for j,n in enumerate(sizes):
        x=126+j*149
        for b,m in enumerate(models):
            q=Z[n][visit]
            p=q['advantage'][m]
            l=x+(b-(len(models)-1)/2)*36
            a=y(p['mean']);lo=y(p['lo']);hi=y(p['hi'])
            out.append(f'<rect x="{l-14}" y="{min(a,y(0))}" width="28" height="{abs(y(0)-a)}" fill="{colors[models.index(m)]}"/><path d="M{l} {lo}V{hi}m-4 0h8M{l-4} {lo}h8" stroke="#122e38" stroke-width="1.4"/>')
        out.append(f'<text x="{x}" y="336" text-anchor="middle">{n} sensors</text>')
    return ''.join(out)+'</g></svg>'
def main():
    main=[];native=[];decision=[];calibration=[];growth=[]
    for n,z in Z.items():
        for w,r in z.items():
            first=w.startswith(('Returning','Late combined','Signal late','Reverse late','Return late','Lifetime'))
            for m,name in enumerate(NAMES):
                q=r['advantage'][m]
                row=[n,w,name,ci(r['remaining'][m]),ci(q),q['wins'],f"{q['median']:.5f}",f"{q['worst']:.5f} · {q['seed']}"]
                if n=='growth':
                    if first:growth.append([w,name,ci(q),ci(r['predict'][m])])
                    continue
                if first:main.append(row)
                else:native.append(row)
                calibration.append([n,w,name,ci(r['prior'][m]),ci(r['predict'][m]),ci(r['left'][m]),ci(r['bid error'][m]) if m not in [1,5,6] else '—'])
            if n!='growth':
                decision.append([n,w,ci(r['expected'][0]),*[ci(r['matched'][m]) for m in range(1,5)]])
    cue=json.loads((BASE/'cue.json').read_text())
    rows=[[k,*[ci(p) for p in r[:-1]],f"{r[-1]:.6f}"] for k,r in cue.items()]
    h=['Sensors','Window','Policy','Remaining','Cost advantage','Wins','Median','Worst · group']
    render(BASE,plot('Response pairs · late', 'Late combined Response',-.07,.07),
        dict(names=NAMES,visits=VISITS,domains=DOMAINS,runs=[records(i) for i in range(36)]),
        small=plot('Returning observations','Returning All',-.010,.010,True),script=(BASE/'explore.js').read_text(),
        cue=table(["Width and visit","Vs Random","Vs uniform","Due to forecast","Residual","Analytic SE"],rows),results=table(h,main),native=table(h,native),
        growth=table(['Window','Policy','Remaining advantage','Prior advantage'],growth),
        matched=table(['Sensors','Window','Expected','Uniform','Bottom','Swapped','Privileged'],decision),
        before=table(['Sensors','Window','Policy','Prior MSE','Cost advantage','Left fraction','Bid MSE'],calibration))
if __name__=='__main__':main()
