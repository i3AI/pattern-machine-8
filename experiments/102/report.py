from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
def ci(u,d=4):return f"{u['mean']:+.{d}f} [{u['lo']:+.{d}f}, {u['hi']:+.{d}f}]"
def plot(n):
    title=f'{n} sites · Agree vs Now'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 510 310" role="img" width="510" height="310"><title>{title}. Mean savings for Agree with and without weight changes</title><rect width="510" height="310" rx="9" fill="#e7efea"/><g font-family="Arial,sans-serif" fill="#122e38" font-size="15">'
    def line(x,y,u,v,c,w):return f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>'
    def txt(x,y,label,size=15,align='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{label}</text>'
    s+=txt(18,30,title,21)+txt(18,54,'All-site error saved per 1,000 offers')
    top=.027 if n==16 else .0033
    X=lambda b:80+396*b/31
    Y=lambda v:251-151*v/top
    for j in range(4):
        v=top*j/3
        s+=line(76,Y(v),481,Y(v),'#b9ccc6',1)+txt(66,Y(v)+5,f'{v:.4f}',14,'end')
    for j in (1,8,16,24,32):s+=txt(X(j-1),271,j,14,'middle')
    for j,(name,color) in enumerate([('Learning','#006e6a'),('Frozen','#b84425')]):
        x=80+180*j
        s+=line(x,78,x+24,78,color,3)+txt(x+34,83,name)
        v=np.array(Z[f'{n}-branch']['All']['curve'])[:,j]
        pts=' '.join(f'{X(b):.2f},{Y(t):.2f}' for b,t in enumerate(v))
        s+=f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{pts}"/><circle cx="{X(31)}" cy="{Y(v[-1])}" r="4" fill="{color}"/>'
    return s+txt(265,296,'Blocks since the offer',16,'middle')+'</g></svg>'
def records():
    data=[]
    for i in range(24):
        a=load(i);n=cfg(i)[1]
        b=a['cases'][:,1];j=a['cases'][:,2]
        data.append(dict(t=a['t'].tolist(),x=a['x'].tolist(),y=a['y'].tolist(),p=a['p'].transpose(1,2,0).tolist(),
            cases=a['cases'].tolist(),probes=a['probe'].tolist(),pairs=(2*a['pair']+1).tolist(),
            bid=a['bids'][0,b,j].tolist(),curve=(a['fork'].mean(3)/64).tolist()))
    return data
def main():
    rows=[];out=[];event=[];profiles=[]
    for n in (16,48):
        z=Z[f'{n}-branch']
        for label in ['All','Pair','Rest']:
            for w in (SPANS if label=='All' else ['late']):
                out.append([n,label,w,*[ci(h,6) for h in z[label][w]]])
        for j,v in enumerate(['Neither','Now only','Agree only','Both']):
            a=np.array(z['All']['classes'][j])[-8:].mean(0)
            event.append([n,v,*[int(np.array(z[key])[:,j].sum()) for key in ['counts','samples','injury']],*[f'{x:+.6f}' for x in a]])
        h=Z[f'{n}-Far-late']
        for j,v in enumerate(NAMES):
            rows.append([n,v,f"{h['mse'][j]:.4f}",f"{100*h['sign'][j]:.1f}%",ci(h['diff'][j]) if j else '—',f"{100*h['swaps'][j]:.2f}%" if j<8 else '—'])
        for label in ('Far-all','Far-equal','Return-first','Return-early','Short-late','Text-all','Ink-all','Life-all'):
            v=Z[f'{n}-{label}'];profiles.append([n,label,f"{v['mse'][0]:.4f}",*[ci(v['diff'][m]) for m in [1,6,8]]])
    render(BASE,plot(16),dict(z=Z,s=records(),names=NAMES),other=plot(48),
        fork=table(['Sites','Where','Window','Learning [95%]','Frozen [95%]','Interaction [95%]'],out),
        offers=table(['Sites','Accepts','Offered','Sampled','Hurt first','Learning','Frozen','Interaction'],event),
        score=table(['Sites','Rule','MSE','Sign error','Rule − Agree [95%]','Moved'],rows),
        returns=table(['Sites','Window','Agree','vs Now','vs Fixed','vs Private'],profiles))
if __name__=='__main__':main()
