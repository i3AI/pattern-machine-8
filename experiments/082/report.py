from score import *
from reports.notebook import render,table
Z,X=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
labels=[f'{DOM[d]} · {n}' for n,d in CASES]
ink='#122e38';teal='#006e6a';red='#b84425';blue='#536f94'
def line(x,y,b,c,w):
    return f'<path d="M{x} {y}H{b}" stroke="{c}" stroke-width="{w}"/>'
def label(x,y,t,size=14,anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
def chart(match=False):
    title='Which contacts share the hidden driver?' if match else 'When did the other ring help?'
    series=['Echo','Raw','Error'] if match else ['First tick','Whole life','Private change']
    colors=[teal,blue,red]
    s=f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="348" viewBox="0 0 540 348" role="img"><title>{title}</title><rect width="540" height="348" rx="8" fill="#edf3ef"/><g font-family="Arial,sans-serif" fill="{ink}">'+label(16,31,title,20)
    for i,name in enumerate(series):
        u=22+148*i
        s+=line(u,57,u+20,colors[i],8)+label(u+28,62,name,16)
    x=lambda v:128+380*v if match else 286+5360*v
    for v in ([0,.25,.5,.75,1] if match else [-.02,-.01,0,.01,.02,.03,.04]):
        s+=f'<path d="M{x(v)} 77V287" stroke="{ink if v==0 else "#c2d5d1"}"/>'+label(x(v),307,f'{v:.0%}' if match else v,14,'middle')
    for i,(keyname,name) in enumerate(zip(Z,labels)):
        y=101+53*i
        s+=label(113,y+5,name,15,'end')
        for j,c in enumerate(colors):
            if match:v=Z[keyname]['Life']['means']['contact'][0][j]
            else:v,l,h=Z[keyname][['Arrival','Life','Dissent'][j]]['One']['Local'][:3]
            a=y+(j-1)*14
            s+=line(x(0),a,x(v),c,10)
            if not match:s+=line(x(l),a,x(h),ink,1.5)+f'<path d="M{x(l)} {a-4}v8M{x(h)} {a-4}v8" stroke="{ink}"/>'
    return s+label(270,333,'Share of matching contacts over life' if match else 'One-step squared error saved by Echo over Local',16,'middle')+'</g></svg>'
def fmt(v):return f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]'
def stats(title,rows):
    return table([title,*labels],[[name,*[fmt(Z[k][w][h][m]) for k in Z]] for name,w,h,m in rows])
def build():
    primary=stats('Echo vs comparison',[(w+' · '+('Known ally vs Local' if m=='ToldLocal' else m),w,'One',m)
        for w,ls in [('Arrival',['ToldLocal','Local','Raw','Error','Shift','Recent','Equal','Peer']),
                     ('Life',['Local','Recent','Fast','Equal','Plain']),('Dissent',['Peer','Local'])] for m in ls]+[('Life +2 · Local','Life','Two','Local')])
    windows=stats('Echo vs Local',[(w,w,'One','Local') for w in ['EarlyB','LateB','EarlyReturn','LateReturn']])
    timing=table(['Peer at change',*labels],[[b,*[fmt(X[k][b]['stats'][0]) for k in Z]] for b in ('Leader','Follower','Other')])
    data=[];detail=''
    for (n,d),name in zip(CASES,labels):
        k=key(n,d);z=Z[k]
        detail+='<details><summary>'+name+'</summary>'+table(['Window','Count',*METHODS],[[w,f"{sum(v['raw']['count']):,}",*[f'{u:.4f} / {b:.4f}' for u,b in zip(*v['means']['loss'])]] for w,v in z.items()])
        detail+=table(['Window','Echo','Raw','Error'],[[w,*[' / '.join(f'{u:.1%}' for u in row) for row in np.array(v['means']['contact']).T]] for w,v in z.items()])+'</details>'
        data.append(dict(name=name,examples=[json.loads(file(s,n).read_text())[k]['examples'] for s in SEEDS],
            windows=[dict(tag=w,loss=v['means']['loss'],match=v['means']['contact'][0],count=sum(v['raw']['count'])) for w,v in z.items()]))
    def opts(names):return ''.join(f'<option value="{i}">{v}</option>' for i,v in enumerate(names))
    render(BASE,chart(),dict(cases=data,names=METHODS),other=chart(True),primary=primary,windows=windows,timing=timing,detail=detail,
           settings=opts(labels),seeds=opts(SEEDS),models=opts(METHODS),periods=opts(next(iter(Z.values()))))
if __name__=='__main__':build()
