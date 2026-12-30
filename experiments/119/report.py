from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"
def num(v):return f"{v['mean']:.4f}"
sizes=['8','32','128']
def records(i):
    x,_=world(i);a=load(i);t=a['time'];n=x.shape[1]
    a['top']=a['axes'].sum(-1)
    curve=[]
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        distant=j in CONTROL;key='top' if distant else 'loss'
        count=np.full((hi-lo)//512,512);count[-1]-=1
        curve.append((a[key][:,lo//B:hi//B].reshape(8,-1,16).sum(2)/count/(2 if distant else n)).tolist())
    layouts=[]
    for m in range(6):
        by=[]
        for k,at in enumerate(t):
            if k//5 not in CONTROL:by.append('');continue
            L=a['links'][m,at//512].astype(int)
            leaves=np.arange(n)
            for sl in layers(n):
                rows=L[2*sl.start:2*sl.stop]
                if sl.start==0:ids=rows.reshape(-1,2)
                else:ids=ids[rows-2*sl.start].reshape(len(rows)//2,-1)
            by.append(''.join('A' if u<n//2 else 'B' for u in perm(i,k//5)[ids.flatten()]))
        layouts.append(by)
    return dict(layout=layouts,curve=curve,t=t.tolist(),x=x[t,:4].tolist(),y=x[t+1,:4].tolist(),p=a['examples'][:,:,:4].tolist(),
        q=a['cutexamples'][:,:,:4].tolist(),levels=(a['levels'][:,t//B,:]/(B*n)).tolist())
def plot(key,title,visit):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,1,2,4,5];colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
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
        for w in ('A late','B late','Return late','Delay late','Intact late'):
            q=z[w]
            for m,name in enumerate(NAMES):
                v=q['diff top'][m]
                primary.append([n,w,name,ci(q['top'][m]),ci(v),v['wins'],f"{v['median']:.4f}",f"{v['worst']:.4f} · {v['seed']}",ci(q['recovered'][m])])
                if m<6:inter.append([n,w,name,*[ci(q[key][m]) for key in ('moves','purity','group','cut top')]])
        for w,r in z.items():
            for m,name in enumerate(NAMES):
                life.append([n,w,name,*[ci(r[key][m]) if key in r and m<len(r[key]) else '—' for key in ('loss','diff loss','top','diff top','left','right','cut top','moves','purity')]])
    for m,name in enumerate(NAMES):
        growth.append([name,*[ci(Z['growth'][w][key][m]) for w,key in [('A late','diff top'),('B late','diff top'),('Return late','diff top'),('Delay late','diff top'),('Intact late','diff top'),('Text2 whole','diff loss'),('Ink2 whole','diff loss')]]])
    render(BASE,plot('top','Prediction error · shuffled sensors ↓','A late'),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(36)]),small=plot('purity','Grouping by source · shuffled sensors ↑','A late'),script=(BASE/'explore.js').read_text(),
        results=table(['Sensors','Visit','Method','Joint error','Saving','Wins','Median','Worst · world','Early minus late'],primary),
        interventions=table(['Sensors','Visit','Method','Exchange rate','Purity','Gain vs Still','Root cut cost'],inter),
        growth=table(['Method','A','B','Return','Delay','Intact','Text sensory','Ink sensory'],growth),
        live=table(['Sensors','Window','Method','Sensory','Saving','Joint','Saving','Left','Right','Root cut','Exchange rate','Purity'],life))
if __name__=='__main__':main()
