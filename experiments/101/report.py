from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
F=json.loads((BASE/'flow.json').read_text())
def ci(u):return f"{u['mean']:+.4f} [{u['lo']:+.4f}, {u['hi']:+.4f}]"
def plot(n):
    title=f'{n} sites · savings over fixed contacts'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 510 306" role="img" width="510" height="306"><title>{title}. Individual worlds and mean</title><rect width="510" height="306" rx="9" fill="#e7efea"/><g font-family="Arial,sans-serif" fill="#122e38" font-size="15">'
    def line(x,y,u,v,c,w):return f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>'
    def txt(x,y,label,size=15,align='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{label}</text>'
    s+=txt(18,32,title,21)+txt(18,58,'Difference in mean squared error · positive favors Exchange')
    X=lambda v:60+400*(v+.2)/.5
    for t in range(-2,4):
        x=X(t/10)
        s+=line(x,76,x,248,'#68807c' if not t else '#c4d5cf',2 if not t else 1)+txt(x,269,f'{t/10:.1f}',14,'middle')
    h=Z[str(n)+'-Far-late']['diff'][6]
    for j,v in enumerate(h['values']):
        x=X(v);y=83+12*j;c='#006e6a' if v>0 else '#b84425'
        s+=txt(15,y+5,j,13)+line(X(0),y,x,y,c,3)+f'<circle cx="{x}" cy="{y}" r="4" fill="{c}"/>'
    s+=line(X(h['lo']),240,X(h['hi']),240,'#122e38',3)
    s+=f'<circle cx="{X(h["mean"])}" cy="240" r="6" fill="#122e38"/>'
    return s+txt(255,294,'Mean and 95% interval  '+ci(h),15,'middle')+'</g></svg>'
def records():
    data=[]
    for i in range(24):
        a=load(i);k,n=cfg(i);e=cuts(n)
        # Six snapshots per controlled visit, sampling the best and worst
        # whole-ring one-block consequences as well as fixed points.
        snaps=[]
        for l,h in zip(e[:5:2],e[1::2]):
            r=a['stats'][0,l+1:h,4]
            snaps.extend([l,l+7,l+223,h-1,l+1+r.argmin(),l+1+r.argmax()])
        ix=np.array(snaps)
        count=64-np.isin(ix,e[1:]-1)
        err=a['loss'][:,ix,2].copy()
        for j,h in enumerate(e[1:]):err[:,ix==h-1]-=a['cross'][:,j,2,None]
        data.append(dict(t=a['t'].tolist(),x=a['x'].tolist(),y=a['y'].tolist(),p=a['p'].transpose(1,2,0).tolist(),
            blocks=ix.tolist(),routes=a['ports'][:,ix].transpose(1,0,2).tolist(),error=(err/count).T.tolist(),
            impact=(a['stats'][0,ix,4]/(64*n)).tolist()))
    return data
def main():
    rows=[];details=[];flows=[]
    for n in [16,48]:
        z=Z[str(n)+'-Far-late']
        for m,v in enumerate(z['mse']):
            rows.append([n,NAMES[m],f'{v:.4f}',f"{100*z['sign'][m]:.1f}%",ci(z['diff'][m]) if m else '—',
                         f"{100*z['match'][m]:.1f}%" if m!=10 else '—'])
        for tag in ('A-late','B-late','Return-late','Short-late','Text-all','Ink-all','Life-all'):
            u=Z[str(n)+'-'+tag]
            details.append([n,tag,f"{u['mse'][0]:.4f}",*[ci(u['diff'][m]) for m in [6,5,10]]])
        for m,counts in enumerate(F[str(n)]['total']):
            flows.append([n,NAMES[m],*[f'{100*b/a:.2f}%' for a,b in zip(counts[::2],counts[1::2])],ci(F[str(n)]['select'][m])])
    score=table(['Sites','Method','MSE','Sign error','Method − Exchange [95%]','Correct source'],rows)
    ret=table(['Sites','Window','Exchange','vs Fixed','vs Locked','vs Private'],details)
    flow=table(['Sites','Method','Take correct','Take other','Leave correct','Keep 32','Selection gap [95%]'],flows)
    render(BASE,plot(16),dict(z=Z,s=records(),names=NAMES),other=plot(48),score=score,ret=ret,flow=flow)
if __name__=='__main__':main()
