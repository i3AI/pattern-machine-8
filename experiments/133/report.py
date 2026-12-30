from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
sizes=['16','32','128']
def ci(v):return f"{v['mean']:.6f} [{v['lo']:.6f}, {v['hi']:.6f}]"
def records(i):
    a=load(i);t=cut(i)//512;curve=[]
    for j,(l,h) in enumerate(zip(t,t[1:])):
        sel=[3] if j in (1,4,7) else list(range(5))
        r=a['score'][l:h][:,:,sel].sum(2)
        stride=8 if j in (1,4,7) else 1
        r=r.reshape(-1,stride,7,6).sum(1)
        e=r[:,:,0]/r[:,:,3]
        curve.append((e[:,4:5]-e).T.tolist())
    return dict(wire=a['wires'][:,:8].tolist(),t=a['time'].tolist(),samples=a['samples'][:,:,:,:8].transpose(1,0,3,2).tolist(),reg=a['regions'][:,:8].tolist(),curve=curve)
def plot(title,visit,base,step,marginal=False):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,1,2]
    names=NAMES
    colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
    for j,m in enumerate(models):
        x=16+(153)*j
        out.append(f'<rect x="{x}" y="46" width="11" height="11" fill="{colors[models.index(m)]}"/><text x="{x+15}" y="57">{names[j]}</text>')
    y=lambda v:306-(v-base)*42/step
    for j in range(6):
        v=round(base+j*step,8) or 0.;h=y(v);color='#122e38' if v==0 else '#d3dedb'
        out.append(f'<path d="M62 {h}H502" stroke="{color}"/><text x="53" font-size="14" y="{h+5}" text-anchor="end">{v:g}</text>')
    for j,n in enumerate(sizes):
        x=126+j*149
        for b,m in enumerate(models):
            key='access' if marginal else 'prior'
            x0=np.subtract(Z[n][visit][key][4]['values'],Z[n][visit][key][m]['values'])*(-100 if marginal else 1)
            lo,hi=np.percentile(x0[draws].mean(1),[2.5,97.5])
            p=dict(mean=x0.mean(),lo=lo,hi=hi)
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
                row=[n,w,name,ci(r['prior'][m]),ci(q),q['wins'],f"{q['worst']:.6f} · {q['seed']}",ci(r['hidden'][m]),ci(r['unseen'][m]),ci(r['fast'][m]),ci(r['correction'][m]),ci(r['access'][m]) if r['access'][m]['hi'] or r['access'][m]['lo'] else '—',ci(r['adv'][m]) if r['access'][m]['hi'] or r['access'][m]['lo'] else '—']
                if n=='growth':
                    if w.startswith('Pooled'):growth.append(row)
                elif w.startswith('Pooled') or w.startswith(('Common end','Many end')):main.append(row)
                elif w.startswith(('Common','Many')):time.append(row)
                else:old.append(row)
    h=['Width','Window','Method','Prior','Saving','Wins','Worst · group','Hidden','Hidden saving','Fast error','Gain from adjustment','Access','Live access advantage']
    render(BASE,plot('Error saved against Random','Pooled Late',-.008,.004),
        dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(36)]),
        small=plot('Extra useful inputs per 100 vs Random','Pooled Late',-2,2,True),script=(BASE/'explore.js').read_text(),
        results=table(h,main),early=table(h,time),native=table(h,old),growth=table(h,growth))
if __name__=='__main__':main()
