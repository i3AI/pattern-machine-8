from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
O=json.loads((BASE/'clocks.json').read_text())
sizes=['16','32','128']
def ci(v):return f"{v['mean']:.6f} [{v['lo']:.6f}, {v['hi']:.6f}]"
def records(i):
    a=load(i);t=cut(i)//512;curve=[]
    for j,(l,h) in enumerate(zip(t,t[1:])):
        sel=[3,7] if j in (2,5,6,7,12,13) else list(range(8))
        r=a['score'][l:h][:,:,sel].sum(2)
        stride=8 if j in (2,5,6,7,12,13) else 1
        r=r.reshape(-1,stride,8,4).sum(1)
        e=r[:,:,0]/r[:,:,3]
        curve.append((e[:,1:2]-e).T.tolist())
    v=a['marks'];population=np.diff(np.r_[0,np.cumsum(np.count_nonzero(v,axis=1))//v.shape[1]])
    timeline=[]
    for tick in a['time']:
        l=int(np.clip(tick-128,0,len(v)-256))
        def marks(row):return [[int(k)+l,int(row[k])] for k in np.flatnonzero(row)]
        timeline.append([l,[marks(row) for row in [*v[l:l+256,:2].T,population[l:l+256],np.arange(l,l+256)%32==31]]])
    return dict(timeline=timeline,t=a['time'].tolist(),samples=a['samples'][:,:,:8,:].transpose(1,0,2,3).tolist(),reg=a['regions'][:,:8].tolist(),curve=curve)
def plot(title,visit,base,step,marginal=False):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,2,3] if not marginal else [4,5]
    names=['Event','Physical','Yoked'] if not marginal else ['Short','Long']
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
            if marginal:
                x0=np.array(O[n]['values'])[:,3,m];lo,hi=np.percentile(x0[draws].mean(1),[2.5,97.5]);p=dict(mean=x0.mean(),lo=lo,hi=hi)
            else:
                x0=np.subtract(Z[n][visit]['prior'][1]['values'],Z[n][visit]['prior'][m]['values'])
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
                row=[n,w,name,ci(r['prior'][m]),ci(q),q['wins'],f"{q['worst']:.6f} · {q['seed']}",ci(r['hidden'][m]),ci(r['unseen'][m]),ci(r['energy'][m])]
                if n=='growth':
                    if w.startswith('Pooled'):growth.append(row)
                elif w.startswith('Pooled') or w.startswith(('Pace end','Reverse end')):main.append(row)
                elif w.startswith(('Pace','Reverse')):time.append(row)
                else:old.append(row)
    h=['Width','Window','Method','Prior','Saving','Wins','Worst · group','Hidden','Hidden saving','Correction power']
    rows=[]
    for n,r in O.items():
        for j,w in enumerate(['Pace','Reverse','Lifetime','Mean of final halves']):
            rows.append([n,w,*["—" if j==2 and k in (4,5,6) else f"{v:.3f} [{r['bounds'][0][j][k]:.3f}, {r['bounds'][1][j][k]:.3f}]" for k,v in enumerate(r['mean'][j])]])
    render(BASE,plot('Savings on delayed responses','Pooled Late',-.004,.004),
        dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(36)]),
        small=plot('Messages per 1,000 ticks','',0,3,True),script=(BASE/'explore.js').read_text(),
        assignment=table(['Width','Window','Events','Timeouts','Fraction','Rate','Short','Long','Long − short','Steps','Delayed','Physical','Ratio','Replaced','Yoked','Foreign','Delayed replaced'],rows),results=table(h,main),early=table(h,time),native=table(h,old),growth=table(h,growth))
if __name__=='__main__':main()
