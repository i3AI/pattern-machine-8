from score import *
from reports.notebook import render,table
Z,X,G=[json.loads((BASE/f).read_text()) for f in ['summary.json','diagnosis.json','paths.json']]
labels=[f'{DOM[d]} · {n}' for n,d,a in CASES[::2]]
ink='#122e38';teal='#006e6a';red='#b84425';blue='#536f94'
def line(x,y,b,c,w):
    return f'<path d="M{x} {y}H{b}" stroke="{c}" stroke-width="{w}"/>'
def label(x,y,t,size=14,anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
def chart(new=False):
    title='Which memory helps on a new triple?' if new else 'Should everyone recall the same episode?'
    series=[('Shared',teal),('Cut',blue),('Fast',red)] if new else [('Apart',teal),('Together',red)]
    s=f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="348" viewBox="0 0 540 348" role="img"><title>{title}</title><rect width="540" height="348" rx="8" fill="#edf3ef"/><g font-family="Arial,sans-serif" fill="{ink}">'+label(16,31,title,20)
    for i,(name,c) in enumerate(series):
        u=22+148*i
        s+=line(u,57,u+20,c,8)+label(u+28,62,name,16)
    x=lambda v:183+895*v
    for v in [-.05,0,.1,.2,.3]:
        s+=f'<path d="M{x(v)} 77V287" stroke="{ink if v==0 else "#c2d5d1"}"/>'+label(x(v),307,v,14,'middle')
    for i,name in enumerate(labels):
        y=101+53*i
        s+=label(113,y+5,name,15,'end')
        for j,(m,c) in enumerate(series):
            k=key(*CASES[2*i+(1 if new or j==0 else 0)])
            v,l,h=Z[k]['New' if new else 'Early']['stats'][m if new else 'Shared'][:3]
            a=y+(j-(len(series)-1)*.5)*14
            s+=line(x(0),a,x(v),c,10)+line(x(l),a,x(h),ink,1.5)+f'<path d="M{x(l)} {a-4}v8M{x(h)} {a-4}v8" stroke="{ink}"/>'
    return s+label(270,333,'Two-step squared error saved by Local',16,'middle')+'</g></svg>'
def fmt(v):return f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]'
def contrasts(title,rows,source=Z):
    return table([title,*labels],[[name,*[fmt((source[key(*c)][w] if w else source[key(*c)])['stats'][m]) for c in CASES[a::2]]] for name,a,w,m in rows])
def build():
    new=contrasts('Local vs',[(m,1,'New',m) for m in ['Shared','Nearby','Recent','Fast','Cut','Average','Direct']]+[('Known vs Zero',1,'New','KnownZero')])
    life=contrasts('Savings',[(SCHED[a]+' · '+w+' · '+('Known vs Zero' if m=='KnownZero' else m),a,w,m) for a in [0,1] for w,m in [('Early','Shared'),('Life','Shared'),('Life','Recent'),('Life','KnownZero'),('Learned','Zero')]])
    extra=contrasts('Unseen pair',[(m,1,None,m) for m in ['Shared','Fast','Cut','Direct']],G)
    detail=''
    data=[]
    for c in CASES:
        k=key(*c);z=Z[k]
        name=DOM[c[1]]+' · '+str(c[0])+' · '+SCHED[c[2]]
        detail+='<details><summary>'+name+'</summary>'+table(['Window','Count',*NAMES],[[w,f"{sum(v['count']):,}",*[f'{u:.4f} / {b:.4f}' if i!=7 else f'— / {b:.4f}' for i,(u,b) in enumerate(zip(*v['means']))]] for w,v in z.items()])+'</details>'
        data.append(dict(name=name,trace=X[k]['mean'],examples=[json.loads(file(s,*c).read_text())['examples'] for s in SEEDS]))
    def opts(names):return ''.join(f'<option value="{i}">{v}</option>' for i,v in enumerate(names))
    render(BASE,chart(),dict(cases=data,names=NAMES),other=chart(True),new=new,life=life,extra=extra,detail=detail,
           settings=opts([v['name'] for v in data]),seeds=opts(SEEDS),models=opts(NAMES))
if __name__=='__main__':build()
