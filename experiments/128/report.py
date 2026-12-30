from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.5f} [{v['lo']:.5f}, {v['hi']:.5f}]"
sizes=['16','32','128']
def records(i):
    a=load(i);t=a['time'];n=cfg(i)[1];curve=[]
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        z=slice(2,4) if j in (1,3,5) else slice(None)
        cost=a['totals'][:,lo//32:hi//32,z,0]
        curve.append((cost.reshape(11,-1,16*cost.shape[2]).sum(2)/(512*n/(2 if j in (1,3,5) else 1))).tolist())
    return dict(kind=a['kind'][:2].tolist(),curve=curve,t=t.tolist(),ids=list(range(8)),
        y=a['target'][:,:8].tolist(),coin=a['coin'][:,:4].tolist(),wire=a['wire'][:,:8].tolist(),
        credit=a['samples'][0][:,[5,6,8,9],:8].tolist(),samples=a['samples'][:,:,:4,:8].tolist())
def plot(title,visit,base,step,marginal=False):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,2,1] if not marginal else [0,7,8]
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
            p=q['prior' if marginal else 'pick'][m]
            l=x+(b-(len(models)-1)/2)*36
            a=y(p['mean']);lo=y(p['lo']);hi=y(p['hi'])
            out.append(f'<rect x="{l-14}" y="{min(a,y(0))}" width="28" height="{abs(y(0)-a)}" fill="{colors[models.index(m)]}"/><path d="M{l} {lo}V{hi}m-4 0h8M{l-4} {lo}h8" stroke="#122e38" stroke-width="1.4"/>')
        out.append(f'<text x="{x}" y="336" text-anchor="middle">{n} sensors</text>')
    return ''.join(out)+'</g></svg>'
def main():
    main=[];native=[];sel=[];growth=[];early=[]
    for n,z in Z.items():
        for w,r in z.items():
            late=w.startswith(('Returning','Late combined','Need late','Switch late','Return late','Risk late','Lifetime'))
            for m,name in enumerate(NAMES):
                if n=='growth':
                    if late:growth.append([w,name,ci(r['forecast'][m]),ci(r['remaining'][m])])
                    continue
                q=r['forecast'][m]
                row=[n,w,name,ci(r['prior'][m]),ci(q),q['wins'],f"{q['median']:.5f}",f"{q['worst']:.5f} · {q['seed']}",ci(r['hidden'][m]),ci(r['remaining'][m])]
                if 'pick' in r:
                    s=r['sampling'][m]
                    sel.append([n,w,name,ci(r['pick'][m]),ci(s),s['wins'],f"{s['median']:.5f}",f"{s['worst']:.5f} · {s['seed']}"])
                if not late:early.append(row)
                elif w.startswith(('Returning','Risk late','Lifetime')):native.append(row)
                else:main.append(row)
    h=['Sensors','Window','Policy','Prior MSE','Prior advantage','Wins','Median','Worst · group','Hidden MSE','Hidden advantage']
    d=json.loads((BASE/'decomposition.json').read_text())
    dec=[[key,*[ci(v) for v in row]] for key,row in d.items()]
    render(BASE,plot('Fraction of useful sources opened', 'Late combined Source',0,.16),
        dict(names=NAMES,visits=VISITS,domains=DOMAINS,runs=[records(i) for i in range(36)]),
        small=plot('Error before inspecting the targets','Late combined Target',0,.2,True),script=(BASE/'explore.js').read_text(),
        explanation=table(['Width, policy and pair','Missed','Error when seen','Power when missed','Cross term'],dec),
        results=table(h,main),native=table(h,native),early=table(h,early),
        growth=table(['Window','Policy','Prior advantage','Hidden advantage'],growth),
        selection=table(['Sensors','Window','Policy','Useful fraction','Sampling advantage','Wins','Median','Worst · group'],sel))
if __name__=='__main__':main()
