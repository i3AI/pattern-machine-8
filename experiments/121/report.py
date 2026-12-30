from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"
def num(v):return f"{v['mean']:.4f}"
sizes=['8','32','128']
def records(i):
    a=load(i);t=a['time'];n=cfg(i)[1];curve=[]
    for lo,hi in zip(cut(i),cut(i)[1:]):
        count=np.full((hi-lo)//512,512);count[-1]-=1
        curve.append((a['loss'][:6,lo//B:hi//B].reshape(6,-1,16).sum(2)/count/n).tolist())
    return dict(curve=curve,t=t.tolist(),x=a['input'][:,:4].tolist(),y=a['target'][:,:4].tolist(),
        p=a['examples'][:,:,:4].tolist(),levels=(a['levels'][:,t//B,:]/(B*n)).tolist(),
        local=a['gains'][t//B,:,:n//4].tolist(),root=a['gains'][t//B,:,-1].tolist(),
        active=active(i,10).astype(int).tolist())
def plot(title,visit,base,step):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,1,2,4,5] if visit=='A late' else [0,1,2,4,7]
    colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
    for j,m in enumerate(models):
        x=17+99*j
        out.append(f'<rect x="{x}" y="46" width="11" height="11" fill="{colors[j]}"/><text x="{x+15}" y="57">{NAMES[m]}</text>')
    y=lambda v:306-(v-base)*42/step
    for j in range(6):
        v=round(base+j*step,8);h=y(v);color='#122e38' if v==0 else '#d3dedb'
        out.append(f'<path d="M54 {h}H502" stroke="{color}"/><text x="41" y="{h+5}" text-anchor="end">{v:g}</text>')
    for j,n in enumerate(sizes):
        x=126+j*149
        for b,m in enumerate(models):
            p=Z[n][visit]['net'][m];l=x+(b-2)*22
            a=y(p['mean']);lo=y(p['lo']);hi=y(p['hi'])
            out.append(f'<rect x="{l-9}" y="{min(a,y(0))}" width="18" height="{abs(y(0)-a)}" fill="{colors[b]}"/><path d="M{l} {lo}V{hi}m-4 0h8M{l-4} {lo}h8" stroke="#122e38" stroke-width="1.4"/>')
        out.append(f'<text x="{x}" y="336" text-anchor="middle">{n} sensors</text>')
    return ''.join(out)+'</g></svg>'
def main():
    primary=[];life=[];growth=[];inter=[];extra=[]
    for n in sizes:
        z=Z[n]
        for w in ('A late','B late','Patch late','Switch late','Again late','Life whole'):
            q=z[w]
            for m,name in enumerate(NAMES):
                v=q['diff'][m]
                primary.append([n,w,name,ci(q['net'][m]),ci(v),v['wins'],f"{v['median']:.4f}",f"{v['worst']:.4f} · {v['seed']}"])
                if m<6:
                    for key in q:
                        if key.startswith('gain '):
                            k=key.split()[1]
                            inter.append([n,w,name,k,ci(q[key][m]),ci(q['remove '+k][m]),*[ci(q[u][m]) if u in q and k=='1' else '—' for u in ('active','inactive','select')]])
        for w,r in z.items():
            for m,name in enumerate(NAMES):
                life.append([n,w,name,*[ci(r[key][m]) if key in r and m<len(r[key]) else '—' for key in ('loss','net','diff','top','diff top','old','new','gain 1','gain root','remove 1','remove root')]])
    wins=['A late','B late','Delay late','Over late','Patch late','Switch late','Again late','Life whole']
    for m,name in enumerate(NAMES):
        growth.append([name,*[ci(Z['growth'][w]['diff'][m]) for w in wins]])
    render(BASE,plot('Savings · scattered effects ↑','A late',-2.4,.8),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(36)]),small=plot('Savings · local persistence ↑','Switch late',0,9),script=(BASE/'explore.js').read_text(),
        results=table(['Sensors','Visit','Method','Net','Local advantage','Wins','Median','Worst · world'],primary),
        interventions=table(['Sensors','Visit','Method','Level','Strength','Deletion cost','Active','Inactive','Difference'],inter),
        growth=table(['Method',*wins],growth),
        live=table(['Sensors','Window','Method','MSE','Net','Local advantage','Target MSE','Target advantage','Original','Added','Base strength','Top strength','Base cost','Top cost'],life))
if __name__=='__main__':main()
