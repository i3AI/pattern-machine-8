from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"
def num(v):return f"{v['mean']:.4f}"
sizes=['8','32','128']
def records(i):
    x,_,_=world(i);a=load(i);t=a['time'];n=x.shape[1]
    a['top']=a['axes'].sum(-1)
    curve=[]
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        distant=j in (0,2,4,7,8,9);key='top' if distant else 'loss'
        count=np.full((hi-lo)//512,512);count[-1]-=1
        curve.append((a[key][:,lo//B:hi//B].reshape(10,-1,16).sum(2)/count/(2 if distant else n)).tolist())
    return dict(memory=a["maps"][:,:-1,-2,7].tolist(),bounds=(cut(i)//512).tolist(),curve=curve,t=t.tolist(),x=x[t,:4].tolist(),y=x[t+1,:4].tolist(),p=a['examples'][:,:,:4].tolist(),
        e=a['eraseexamples'][:,:,:4].tolist(),q=a['cutexamples'][:,:,:4].tolist(),levels=(a['levels'][:,t//B,:]/(B*n)).tolist())
def plot(key,title,visit):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,1,4,5,7];colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
    for j,m in enumerate(models):
        x=17+99*j
        out.append(f'<rect x="{x}" y="46" width="11" height="11" fill="{colors[j]}"/><text x="{x+15}" y="57">{NAMES[m]}</text>')
    for v in [0,.3,.6,.9,1.2]:
        y=308-v*180
        out.append(f'<path d="M54 {y}H502" stroke="#d3dedb"/><text x="41" y="{y+5}" text-anchor="end">{v:.1f}</text>')
    for j,n in enumerate(sizes):
        x=126+j*149
        for b,m in enumerate(models):
            p=Z[n][visit][key][m];l=x+(b-2)*22
            y=308-p['mean']*180;lo=308-p['lo']*180;hi=308-p['hi']*180
            out.append(f'<rect x="{l-9}" y="{y}" width="18" height="{308-y}" fill="{colors[b]}"/><path d="M{l} {lo}V{hi}m-4 0h8M{l-4} {lo}h8" stroke="#122e38" stroke-width="1.5"/>')
        out.append(f'<text x="{x}" y="336" text-anchor="middle">{n} sensors</text>')
    return ''.join(out)+'</g></svg>'
def main():
    primary=[];life=[];growth=[];inter=[]
    for n in sizes:
        z=Z[n]
        for w in ('A late','B late','Window late','Flip late'):
            q=z[w]
            for m,name in enumerate(NAMES):
                v=q['diff top'][m]
                primary.append([n,w,name,ci(q['fast'][m]),ci(q['slow'][m]),ci(q['top'][m]),ci(v),v['wins'],f"{v['median']:.4f}",f"{v['worst']:.4f} · {v['seed']}",ci(q['diff fast'][m]),ci(q['diff slow'][m])])
                if m<8:inter.append([n,w,name,*[ci(q[key][m]) for key in ('erase fast','erase slow','selective','cut fast','cut slow')]])
        for w,r in z.items():
            for m,name in enumerate(NAMES):
                life.append([n,w,name,*[ci(r[key][m]) if key in r and m<len(r[key]) else '—' for key in ('loss','diff loss','top','diff top','fast','slow','left','right','cut top','erase top','root','sites')]])
    for m,name in enumerate(NAMES):
        growth.append([name,*[ci(Z['growth'][w][key][m]) for w,key in [('A late','diff top'),('B late','diff top'),('Return late','diff top'),('Fast late','diff top'),('Window late','diff top'),('Flip late','diff top'),('Text2 whole','diff loss'),('Ink2 whole','diff loss')]]])
    taps=[]
    for n in sizes:
        for j,w in [(8,'Window late'),(9,'Flip late')]:
            q=Z[n][w]
            for sig in (1,-1):
                ix=[k for k in range(12) if sign(3*k,j)==sig]
                for m in range(8):
                    mean=lambda key:np.mean(np.array(q[key][m]['values'])[ix])
                    taps.append([n,w,'Smooth' if sig>0 else 'Alternating',NAMES[m],*[f"{mean(key):.4f}" for key in ('slow','fast','root','sites','cut slow','erase slow')]])
    render(BASE,plot('top','Joint error · one delay ↓','A late'),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(36)]),small=plot('slow','Window error · after reversal ↓','Flip late'),script=(BASE/'explore.js').read_text(),
        taps=table(["Sensors","Visit","Sign","Model","Window error","Fast error","Root r","Other sites","Cut cost","Erase cost"],taps),
        results=table(['Sensors','Visit','Method','Fast','Slow','Joint','Saving','Wins','Median','Worst · world','Fast saving','Slow saving'],primary),
        interventions=table(['Sensors','Visit','Method','Erase fast','Erase slow','Difference','Cut fast','Cut slow'],inter),
        growth=table(['Method','A joint','B joint','Return joint','Fast joint','Window joint','Flip joint','Text sensory','Ink sensory'],growth),
        live=table(['Sensors','Window','Method','Sensory','Saving','Joint','Saving','Fast','Slow','Left in Fast','Right in Fast','Cut joint','Erase joint','Root r','Other sites'],life))
if __name__=='__main__':main()
