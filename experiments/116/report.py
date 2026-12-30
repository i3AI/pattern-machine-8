from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"
def num(v):return f"{v['mean']:.4f}"
sizes=['8','32','128']
def records(i):
    x,_,_=world(i);a=load(i);t=a['time'];n=x.shape[1]
    curve=[]
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        distant=j in (0,2,4,7);key='top' if distant else 'loss'
        count=np.full((hi-lo)//512,512);count[-1]-=1
        curve.append((a[key][:,lo//B:hi//B].reshape(10,-1,16).sum(2)/count/(2 if distant else n)).tolist())
    return dict(curve=curve,t=t.tolist(),x=x[t,:4].tolist(),y=x[t+1,:4].tolist(),p=a['examples'][:,:,:4].tolist(),
        q=a['cutexamples'][:,:,:4].tolist(),levels=(a['levels'][:,t//B,:]/(B*n)).tolist())
def plot(key,title,visit):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,1,2,4,9];colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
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
    primary=[];life=[];growth=[]
    for n in sizes:
        z=Z[n];q=z['A late']
        for m,name in enumerate(NAMES):
            v=q['reuse top'][m];d=q['diff top'][m]
            primary.append([n,name,ci(q['top'][m]),ci(v),v['wins'],f"{v['median']:.4f}",f"{v['worst']:.4f} · {v['seed']}",ci(q['loss'][m]),ci(q['reuse loss'][m]),ci(d),d['wins'],f"{d['median']:.4f}",f"{d['worst']:.4f} · {d['seed']}",ci(q['diff loss'][m])])
        for w,r in z.items():
            for m,name in enumerate(NAMES):
                life.append([n,w,name,*[ci(r[key][m]) if key in r and m<len(r[key]) else '—' for key in ('loss','reuse loss','diff loss','cut loss','top','reuse top','diff top','cut top','source','align')]])
    for m,name in enumerate(NAMES):
        for key in ('diff','reuse'):
            growth.append([name,'Random' if key=='diff' else 'Reuse',*[ci(Z['growth'][w][key+' '+k][m]) for w,k in [('A late','top'),('A late','loss'),('B late','top'),('Return late','top'),('Text2 whole','loss'),('Ink2 whole','loss')]]])
    render(BASE,plot('top','Distant error · top link only ↓','A late'),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(36)]),small=plot('top','Distant error · uneven gains ↓','B late'),script=(BASE/'explore.js').read_text(),
        results=table(['Sensors','Method','Distant error','Reuse saving','Wins','Median','Worst · world','Sensory error','Reuse saving','Random saving','Wins','Median','Worst · world','Random saving on sensors'],primary),
        growth=table(['Method','Savings by','A distant','A sensory','B distant','Return distant','Text sensory','Ink sensory'],growth),
        live=table(['Sensors','Window','Method','Sensory','Reuse saving','Random saving','Cut cost','Distant','Reuse saving','Random saving','Cut cost','Input overlap','Output overlap'],life))
if __name__=='__main__':main()
