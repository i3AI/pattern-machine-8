from score import *
from reports.notebook import render,table
Z,X=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
labels=[f'{DOM[d]} · {n}' for n,d in CASES]
ink='#122e38';teal='#006e6a';red='#b84425';blue='#536f94'
def line(x,y,b,c,w):
    return f'<path d="M{x} {y}H{b}" stroke="{c}" stroke-width="{w}"/>'
def label(x,y,t,size=14,anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
def chart(bridge=False):
    title='Where did age information help?' if bridge else 'Can a short message improve recall?'
    series=['Reading the message','Choosing partners'] if bridge else ['One tick ahead','Two ticks ahead']
    colors=[teal,red]
    s=f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="348" viewBox="0 0 540 348" role="img"><title>{title}</title><rect width="540" height="348" rx="8" fill="#edf3ef"/><g font-family="Arial,sans-serif" fill="{ink}">'+label(16,31,title,20)
    for i,name in enumerate(series):
        u=20+252*i
        s+=line(u,57,u+20,colors[i],8)+label(u+28,62,name,16)
    x=lambda v:270+48*v if bridge else 334+33*v
    for v in ([-2,0,2,4] if bridge else [-6,-4,-2,0,2,4]):
        s+=f'<path d="M{x(v)} 77V287" stroke="{ink if v==0 else "#c2d5d1"}"/>'+label(x(v),307,v,14,'middle')
    for i,(keyname,name) in enumerate(zip(Z,labels)):
        y=101+53*i
        s+=label(113,y+5,name,15,'end')
        for j,c in enumerate(colors):
            row=X[keyname][['BridgeTranslate','AgeBridge'][j]][0] if bridge else Z[keyname]['Life'][['One','Two'][j]]['Local']
            v,l,h=np.array(row[:3])*1000
            a=y+(j-.5)*17
            s+=line(x(0),a,x(v),c,12)+line(x(l),a,x(h),ink,1.5)+f'<path d="M{x(l)} {a-4}v8M{x(h)} {a-4}v8" stroke="{ink}"/>'
    return s+label(270,333,('One-step error saved by age information' if bridge else 'Error saved by Translate over Local')+' per 1,000 forecasts',15,'middle')+'</g></svg>'
def fmt(v):return f'{v[0]:+.5f} [{v[1]:+.5f}, {v[2]:+.5f}]'
def stats(title,rows):
    return table([title,*labels],[[name,*[fmt(Z[k][w][h][m]) for k in Z]] for name,w,h,m in rows])
def build():
    primary=stats('Translate vs comparison',[('Told vs Local','Life','One','ToldLocal')]+[(m,'Life','One',m) for m in METHODS[1:]]+[(m+' · two ticks','Life','Two',m) for m in ['Local','Age']])
    windows=stats('Translate vs Local',[(w,w,'One','Local') for w in ['Replaced','Arrival','Early','Dissent','EarlyB','LateB','EarlyReturn','LateReturn']])
    bridge=table(['Savings per forecast',*labels],[[name+' · +'+str(h+1),*[fmt(X[k][tag][h]) for k in Z]] for h in range(2) for name,tag in [('Bridge vs Translate','BridgeTranslate'),('Age vs Bridge','AgeBridge'),('Bridge vs Local','BridgeLocal')]])
    link=table(['Partner rule',*labels],[[m,*[f"{Z[k]['Life']['means']['contact'][i]:.1%}" for k in Z]] for i,m in enumerate(METHODS[:4])])
    data=[];detail=''
    for (n,d),name in zip(CASES,labels):
        k=key(n,d);z=Z[k]
        detail+='<details><summary>'+name+'</summary>'+table(['Window','Count',*METHODS],[[w,f"{sum(v['raw']['count']):,}",*[f'{u:.5f} / {b:.5f}' for u,b in zip(*v['means']['loss'])]] for w,v in z.items()])
        detail+=table(['Window',*METHODS[:4]],[[w,*[f'{u:.1%}' for u in v['means']['contact']]] for w,v in z.items()])+'</details>'
        data.append(dict(name=name,examples=[json.loads((BASE/'examples'/file(s,n).name).read_text())[k] for s in SEEDS],
            windows=[dict(tag=w,loss=v['means']['loss'],count=sum(v['raw']['count'])) for w,v in z.items()]))
    def opts(names):return ''.join(f'<option value="{i}">{v}</option>' for i,v in enumerate(names))
    render(BASE,chart(),dict(cases=data,names=METHODS),other=chart(True),primary=primary,windows=windows,bridge=bridge,link=link,detail=detail,
           settings=opts(labels),seeds=opts(SEEDS),models=opts(METHODS),periods=opts(next(iter(Z.values()))))
if __name__=='__main__':build()
