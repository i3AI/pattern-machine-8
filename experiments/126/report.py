from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.5f} [{v['lo']:.5f}, {v['hi']:.5f}]"
sizes=['16','32','128']
def records(i):
    a=load(i);t=a['time'];n=cfg(i)[1];curve=[];paths=[];evidence=[]
    for lo,hi in zip(cut(i),cut(i)[1:]):
        count=np.full((hi-lo)//512,512);count[-1]-=1
        curve.append((a['loss'][:,lo//B:hi//B].reshape(12,-1,16).sum(2)/count/n).tolist())
    kind=a["kind"]
    _,history=lineage(a,cut(i)//32)
    for k,l in enumerate(t):
        f=a['terms'][k];v=np.zeros((2*n-4,16));v[:16]=np.eye(16);path=[]
        for s in layers(n):
            sl=slice(s.start*4,s.stop*4);h=v[sl]
            path.append(f[s].ravel()@h)
            if s.stop<n//2-1:v[n+2*s.start:n+2*s.stop]=np.einsum('sji,sik->sjk',a['sampleT'][k,s,1],h.reshape(-1,4,16)).reshape(-1,16)
        paths.append(np.array(path).T.tolist())
        b=l//32
        if k%5==4:b-=2
        scores=a['trial'][b,:4]/128
        delta=(a['alternate'][b+1,:4]-a['trial'][b+1,:4,0])/128
        evidence.append(dict(block=int(b),who=[h[b,:4].tolist() for h in history],gain=a['strength'][0,b,:4].tolist(),cost=scores.tolist(),next=delta.tolist()))
    return dict(evidence=evidence,kind=kind.tolist(),curve=curve,t=t.tolist(),x=a['input'][:,:16].tolist(),y=a['target'][:,:16].tolist(),
        p=a['examples'][:,:,:16].tolist(),terms=paths)
def plot(title,visit,base,step,marginal=False):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,1]
    names=['Bits','Ink'] if marginal else ['After interruption','All switches']
    colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
    for j,m in enumerate(models):
        x=16+(155 if marginal else 230)*j
        out.append(f'<rect x="{x}" y="46" width="11" height="11" fill="{colors[models.index(m)]}"/><text x="{x+15}" y="57">{names[j]}</text>')
    y=lambda v:306-(v-base)*42/step
    for j in range(6):
        v=round(base+j*step,8) or 0.;h=y(v);color='#122e38' if v==0 else '#d3dedb'
        out.append(f'<path d="M62 {h}H502" stroke="{color}"/><text x="51" y="{h+5}" text-anchor="end">{v:g}</text>')
    for j,n in enumerate(sizes):
        x=126+j*149
        for b,m in enumerate(models):
            q=Z[n][visit]
            p=q['diff '+['Bits','Ink'][m]][1] if marginal else {k:v*1000 for k,v in q['saving'][4+m].items() if k in ('lo','hi','mean')}
            l=x+(b-(len(models)-1)/2)*36
            a=y(p['mean']);lo=y(p['lo']);hi=y(p['hi'])
            out.append(f'<rect x="{l-14}" y="{min(a,y(0))}" width="28" height="{abs(y(0)-a)}" fill="{colors[models.index(m)]}"/><path d="M{l} {lo}V{hi}m-4 0h8M{l-4} {lo}h8" stroke="#122e38" stroke-width="1.4"/>')
        out.append(f'<text x="{x}" y="336" text-anchor="middle">{n} sensors</text>')
    return ''.join(out)+'</g></svg>'
def main():
    primary=[];life=[];growth=[];select=[];diagnosis=[];raw=[]
    for n in sizes:
        z=Z[n]
        r=z['Returns whole']
        for k,key in enumerate(['Away, matching','Away, other','At home','Untrained','Away, match across interruption','All']):
            select.append([n,key,ci(r['promote'][k]),ci(r['saving'][k])])
        diagnosis.append([n,*[ci(s) for s in r['usage']]])
        for w,r in z.items():
            for m,name in enumerate(NAMES):
                life.append([n,w,name,*[ci(r[k][m]) if k in r else '—' for k in ('loss','net','diff','target','other')]])
            if 'All' not in r:continue
            for d in DOMAINS+['Bits','All']:
                for m,name in enumerate(NAMES):
                    v=r['diff '+d][m]
                    if w=='Returns whole':primary.append([n,d,name,ci(r[d][m]),ci(v),v['wins'],f"{v['median']:.5f}",f"{v['worst']:.5f} · {v['seed']}"])
                    raw.append([n,w,d,name,ci(r[d][m]),ci(v),ci(r['common '+d][m])])
    for d in DOMAINS+['Bits','All']:
        for m,name in enumerate(NAMES):
            growth.append([d,name,*[ci(Z['growth']['Returns whole'][k+d][m]) for k in ('diff ','common ')]])
    hist=json.loads((BASE/'history.json').read_text())
    hx=[[n,key,*[f"{v['mean']:.7f} [{v['lo']:.7f}, {v['hi']:.7f}]" for v in rec]] for n,d in hist.items() for key,rec in d.items()]
    render(BASE,plot('Local error saved per 1,000 readings', 'Returns whole',-.9,.3),
        dict(names=NAMES,visits=VISITS,domains=DOMAINS,runs=[records(i) for i in range(36)]),
        follow=table(['Sensors','History','Promotions','Saving'],hx),
        small=plot('Roam advantage over Private','Returns whole',-.012,.006,True),script=(BASE/'explore.js').read_text(),
        results=table(['Sensors','Source','Method','MSE','Roam advantage','Wins','Median','Worst · group'],primary),
        selection=table(['Sensors','Last practice','Promotion fraction','Next saving'],select),
        growth=table(['Source','Method','All lanes','Common four'],growth),
        deletion=table(['Sensors','Slept through spatial','Median gap','Longest gap','Effective fraction','Never trained'],diagnosis),
        native=table(['Sensors','Window','Source','Method','MSE','Roam advantage','Common four advantage'],raw),
        live=table(['Sensors','Window','Method','MSE','Net','Roam advantage','Target MSE','Other error'],life))
if __name__=='__main__':main()
