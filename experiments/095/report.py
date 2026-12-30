from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
R=json.loads((BASE/'diagnosis.json').read_text())
def ci(s):return f"{s['mean']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]"
def chart(q):
    title=TASKS[q]+' · endpoint error saved (%)'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 484 286" width="484" height="286" role="img"><title>{title}</title><rect width="484" height="286" rx="8" fill="#e8efea"/><g fill="#122e38" font-family="Arial,sans-serif" font-size="15">'
    def line(x,y,r,t,c,w):return f'<path d="M{x} {y}L{r} {t}" stroke="{c}" stroke-width="{w}"/>'
    def label(x,y,m,size=15,a='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{a}">{m}</text>'
    s+=label(18,31,title,21)
    pos=lambda v:100+5.2*v
    for v in range(0,61,20):
        x=pos(v)
        s+=line(x,77,x,252,'#89a09d' if not v else '#cbd9d4',1)+label(x,273,v,15,'middle')
    for i,(method,color) in enumerate([('Return','#006e6a'),('Near','#bd4924'),('Wired','#57748c')]):
        s+=line(20+i*145,56,44+i*145,56,color,4)+label(54+i*145,61,method)
        for j,d in enumerate(D):
            r=Z[f'{d}-{q}']['gains'][method]
            y=94+60*j+13*i
            if i==0:s+=label(15,y+18,str(d)+' links')
            x=pos(r['mean'])
            s+=line(100,y,x,y,color,5)
            s+=f'<circle cx="{x}" cy="{y}" r="3.7" fill="{color}"/>'+line(pos(r['lo']),y,pos(r['hi']),y,'#122e38',1.8)
    return s+'</g></svg>'
def sample(k,d,o,a):
    t=a[f't{o}']
    return dict(t=t.tolist(),x=a[f'obs{o}'][:,0].tolist(),target=a[f'y{o}'].tolist(),
                ex=a[f'ex{o}'].transpose(1,0,2).tolist(),pick=a['select'][0].tolist(),
                code=a[f'code{o}'][0,:,-d:].tolist())
def main():
    samples={}
    for d in D:
        for k in range(20):
            a=load(k,d)
            for o in range(2):samples[f'{d}-{k}-{o}']=sample(k,d,o,a)
    lab=lambda d,q:f'{d} · {TASKS[q]}'
    pairs=[(d,q) for d in D for q in range(2)]
    metrics=table(['Links · task','Endpoint','Other sites','All sites','vs Near (pt)','vs Direct (pt)'],
        [[lab(d,q),*[ci(v['parts'][s]) for s in ('end','other','whole')],ci(v['diff']['Near']),ci(v['diff']['Direct'])]
         for d,q in pairs for v in [Z[f'{d}-{q}']]])
    def pct(x):return f'{100*x:.2f}%'
    diag=table(['Links · task','Signal reaches end','≥2 zero factors','Mean |correlation|','Exact up to sign'],
        [[lab(d,q),pct(v['pass']['mean']),pct(v['blocked']['mean']),f"{v['corr']['mean']:.4f}",pct(Z[f'{d}-{q}']['mse'][0][4])]
         for d,q in pairs for v in [R[f'{d}-{q}-all']]])
    visits=table(['Links · task','First visit','Middle visit','Return','First 128 back','Last 2,048 back'],
        [[lab(d,q),*[ci(v) for v in w['all']],ci(w['early'][2]),ci(w['late'][2])] for d,q in pairs for w in [Z[f'{d}-{q}']['windows']]])
    render(BASE,chart(1),dict(s=samples,z=Z,names=NAMES),copy=chart(0),metrics=metrics,diag=diag,visits=visits)
if __name__=='__main__':main()
