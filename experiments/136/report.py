from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
A=json.loads((BASE/'axis.json').read_text())
sizes=['16','32','128']
def ci(v):return f"{v['mean']:.7g} [{v['lo']:.7g}, {v['hi']:.7g}]"
def records(i):
    a=load(i);t=cut(i)//1024;curve=[]
    for j,(l,h) in enumerate(zip(t,t[1:])):
        sel=[3,7] if j>=11 else [3] if j in (1,4,7) else list(range(5))
        r=a['score'][l:h][:,:,sel].sum(2)
        stride=16 if j>=11 else 4 if j in (1,4,7) else 1
        r=r.reshape(-1,stride,9,7).sum(1)
        metrics=[]
        for column in (0,5,6):
            e=r[:,:,column]/r[:,:,4]
            metrics.append(((1e6*(e[:,1:2]-e)) if column!=6 else e*100).T.tolist())
        curve.append(metrics)
    return dict(axis=A["records"][i],t=a['time'].tolist(),samples=a['samples'][:,:,:8,:].transpose(1,0,2,3).tolist(),reg=a['regions'][a['time']//1024,:8].tolist(),curve=curve)
def plot(title,visit,marginal=False):
    key='local' if marginal else 'prior'
    bars={}
    for n in sizes:
        for m in [0,3,2]:
            x0=np.subtract(Z[n][visit][key][1]['values'],Z[n][visit][key][m]['values'])*1e6
            lo,hi=np.percentile(x0[draws].mean(1),[2.5,97.5])
            bars[n,m]=dict(mean=x0.mean(),lo=lo,hi=hi)
    left=min(0,min(x['lo'] for x in bars.values()))
    right=max(0,max(x['hi'] for x in bars.values()))
    for step in [k*10**r for r in range(-8,9) for k in [1,1.5,2,2.5,3,4,5,6,8]]:
        base=np.floor(left/step)*step
        if right<=base+step*5:break
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,3,2]
    names=NAMES
    colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
    for j,m in enumerate(models):
        x=16+(153)*j
        out.append(f'<rect x="{x}" y="46" width="11" height="11" fill="{colors[models.index(m)]}"/><text x="{x+15}" y="57">{names[m]}</text>')
    y=lambda v:306-(v-base)*42/step
    for j in range(6):
        v=round(base+j*step,8) or 0.;h=y(v);color='#122e38' if v==0 else '#d3dedb'
        out.append(f'<path d="M62 {h}H502" stroke="{color}"/><text x="53" font-size="14" y="{h+5}" text-anchor="end">{v:g}</text>')
    for j,n in enumerate(sizes):
        x=126+j*149
        for b,m in enumerate(models):
            p=bars[n,m]
            l=x+(b-(len(models)-1)/2)*36
            a=y(p['mean']);lo=y(p['lo']);hi=y(p['hi'])
            out.append(f'<rect x="{l-14}" y="{min(a,y(0))}" width="28" height="{abs(y(0)-a)}" fill="{colors[models.index(m)]}"/><path d="M{l} {lo}V{hi}m-4 0h8M{l-4} {lo}h8" stroke="#122e38" stroke-width="1.4"/>')
        out.append(f'<text x="{x}" y="336" text-anchor="middle">{n} sensors</text>')
    return ''.join(out)+'</g></svg>'
def main():
    main=[];old=[];growth=[];time=[]
    for n,z in Z.items():
        for w,r in z.items():
            for m,name in enumerate(NAMES):
                q=r['saving'][m]
                row=[n,w,name,ci(r['prior'][m]),ci(q),q['wins'],f"{q['worst']:.7g} · {q['seed']}",ci(r['hidden'][m]),ci(r['unseen'][m]),ci(r['middle'][m]),ci(r['zmse'][m]),ci(r['local'][m]),ci(r['lmse'][m]),ci(r['limit'][m]),ci(r['upper'][m])]
                if n=='growth':
                    if w.startswith('Pooled'):growth.append(row)
                elif w.startswith('Pooled') or w.startswith(('Link end','Invert end')):main.append(row)
                elif w.startswith(('Link','Invert')):time.append(row)
                else:old.append(row)
    h=['Width','Window','Method','Prior','Saving','Wins','Worst · group','Hidden','Hidden saving','Middle error','Middle saving','Local error','Local saving','Gain at 4','Upper error']
    own=[]
    for n,z in json.loads((BASE/'own.json').read_text()).items():
        for w,r in z.items():
            for m in [0,1,2,4,5,7,8]:
                own.append([n,w,NAMES[m],ci(r['prior'][m]),r['prior'][m]['wins'],ci(r['hidden'][m]),ci(r['middle'][m])])
    render(BASE,plot('Sensor error saved against Two × 10⁶','Pooled Late'),
        dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(36)]),
        small=plot('Saved at reversals against Two × 10⁶','Pooled Changed'),script=(BASE/'explore.js').read_text(),
        own=table(['Width','Window','Against','Own saving','Wins','Hidden saving','Middle saving'],own),results=table(h,main),early=table(h,time),native=table(h,old),growth=table(h,growth))
if __name__=='__main__':main()
