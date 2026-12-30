from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"
def num(v):return f"{v['mean']:.4f}"
O=json.loads((BASE/'oracle.json').read_text())
sizes=['8','32','128']
def records(i):
    x,_,_=world(i);a=load(i);t=a['time'];n=x.shape[1]
    return dict(t=t.tolist(),x=x[t,:4].tolist(),y=x[t+1,:4].tolist(),p=a['examples'][:,:,:4].tolist(),
        q=a['cutexamples'][:,:,:4].tolist(),levels=(a['levels'][:,t//B,:]/(B*n)).tolist())
def plot(key,title):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,3,5,7,9];colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
    for j,m in enumerate(models):
        x=17+99*j
        out.append(f'<rect x="{x}" y="46" width="11" height="11" fill="{colors[j]}"/><text x="{x+15}" y="57">{NAMES[m]}</text>')
    for v in [0,.3,.6,.9,1.2]:
        y=308-v*180
        out.append(f'<path d="M54 {y}H502" stroke="#d3dedb"/><text x="41" y="{y+5}" text-anchor="end">{v:.1f}</text>')
    for j,n in enumerate(sizes):
        x=126+j*149
        for b,m in enumerate(models):
            p=Z[n]['A late'][key][m];l=x+(b-2)*22
            y=308-p['mean']*180;lo=308-p['lo']*180;hi=308-p['hi']*180
            out.append(f'<rect x="{l-9}" y="{y}" width="18" height="{308-y}" fill="{colors[b]}"/><path d="M{l} {lo}V{hi}m-4 0h8M{l-4} {lo}h8" stroke="#122e38" stroke-width="1.5"/>')
        out.append(f'<text x="{x}" y="336" text-anchor="middle">{n} sensors</text>')
    return ''.join(out)+'</g></svg>'
def main():
    primary=[];life=[];growth=[];oracle=[]
    for n in sizes:
        z=Z[n];q=z['A late']
        for m,name in enumerate(NAMES):
            v=q['diff top'][m]
            primary.append([n,name,ci(q['top'][m]),ci(v),v['wins'],f"{v['median']:.4f}",f"{v['worst']:.4f} · {v['seed']}",ci(q['loss'][m]),ci(q['diff loss'][m])])
            if m<8:
                r=O[n][name]
                oracle.append([n,name,*[ci(r[key]) for key in ('top','root top','all top','product','live','all')]])
        for w,r in z.items():
            for m,name in enumerate(NAMES):
                life.append([n,w,name,*[ci(r[key][m]) if key in r and m<len(r[key]) else '—' for key in ('loss','diff loss','cut loss','top','diff top','cut top','align')]])
    for m,name in enumerate(NAMES):
        growth.append([name,*[ci(Z['growth'][w][k][m]) for w,k in [('A late','diff top'),('A late','diff loss'),('B late','diff top'),('Return late','diff top'),('Text2 whole','diff loss'),('Ink2 whole','diff loss')]]])
    render(BASE,plot('top','Distant prediction error ↓'),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(36)]),small=plot('loss','Average sensory error ↓'),script=(BASE/'explore.js').read_text(),
        results=table(['Sensors','Method','Distant error','Joint saving','Wins','Median','Worst · world','Sensory error','Joint saving'],primary),
        growth=table(['Method','A distant','A sensory','B distant','Return distant','Text sensory','Ink sensory'],growth),
        live=table(['Sensors','Window','Method','Sensory','Joint saving','Cut cost','Distant','Joint saving','Cut cost','Alignment'],life),
        oracle=table(['Sensors','Basis','Distant','Replace root','Replace all','Joint overlap','Sensory','Replace all'],oracle))
if __name__=='__main__':main()
