from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
V=json.loads((BASE/'visits.json').read_text())
def fmt(v):return f'{v:.3f}'
def ci(u):return f"{u['mean']:.4f} [{u['lo']:.4f}, {u['hi']:.4f}]"
def plot(d):
    title=f'{d} links · {d+2} ticks before forecast'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 510 304" role="img" width="510" height="304"><title>{title}. Squared error by practice</title><rect width="510" height="304" rx="9" fill="#e7efea"/><g font-family="Arial,sans-serif" fill="#122e38" font-size="15">'
    def line(x,y,u,v,c,w):return f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>'
    def txt(x,y,label,size=15,align='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{label}</text>'
    s+=txt(18,30,title,21)+txt(18,54,'Mean squared error')
    top=1.2
    pos=lambda v:247-153*(v-.4)/(top-.4)
    for j in range(5):
        v=.4+j*.2;y=pos(v)
        s+=line(52,y,484,y,'#c1d2ce',1)+txt(42,y+5,f'{v:.1f}',14,'end')
    Xp=lambda j:52+432*(j+1)/24
    for j in [-1,5,11,17,23]:s+=txt(Xp(j),268,32*(j+1),14,'middle')
    for i,(name,c,m) in enumerate([('Fold','#006e6a',0),('Gate','#b84425',6),('Uncued ideal','#55696e',-1)]):
        x=52+i*125
        s+=line(x,75,x+20,75,c,3)+txt(x+28,80,name)
        if m<0:s+=f'<path d="M52 {pos(.68)} H484" stroke="{c}" stroke-width="2" stroke-dasharray="4 5"/>'
        else:
            v=Z[f'{d}-Together']['curve'][m]
            assert min(v)>.4 and max(v)<top
            pts=' '.join(f'{Xp(j)} {pos(t):.3f}' for j,t in enumerate(v))
            s+=f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3"/><circle cx="484" cy="{pos(v[-1])}" r="5" fill="{c}"/>'
    return s+txt(265,292,'Blocks since visit began',15,'middle')+'</g></svg>'
def records():
    samples=[]
    for i in range(48):
        a=load(i)
        ex=np.arange(0,len(a['u']),16)
        samples.append(dict(t=a['t'].tolist(),x=a['x'].tolist(),y=a['y'].tolist(),p=a['p'].transpose(1,2,0).tolist(),
            u=a['u'][ex].tolist(),pol=int(a['pol'][0]),source=a['source'][ex].tolist(),target=a['observed'][ex].tolist(),
            local=a['local'][ex].tolist(),answer=a['table'][:,ex].transpose(1,0,2).tolist()))
    return samples
def main():
    rows=[];audit=[];order=[];energy=[]
    for d in [4,8]:
        for w in ['practice','late']:
            a=Z[f'{d}-Together'][w]
            tag=f'{d} · '+('192' if w=='practice' else '768')
            rows.append([tag,*[fmt(a['mse'][m]) for m in (0,6,7,2,3)],ci(a['diff'][6]),f"{100*a['error'][0]:.1f}%"])
            audit.append([tag,ci(a['strength'][0]),ci(a['benefit'][0]),ci(a['over'][4]),ci(a['over'][5])])
        for j,name in enumerate(['First','Middle','Return']):
            v=V[f'{d}-Together-{j}']
            order.append([f'{d} · {name}',ci(v['mse'][0]),fmt(v['mse'][6]['mean']),fmt(v['mse'][2]['mean']),ci(v['benefit'][0])])
        for name,row in zip(['x','y','cue'],a['ledger']):
            energy.append([f'{d} · {name}',*[f'{x*100:.3f}%' for x in row]])
    score=table(['Links · blocks','Fold','Gate','Linear','ReLU','Stop','Gate − Fold [95%]','Fold sign error'],rows)
    test=table(['Links · blocks','Cue interaction','Benefit','Benefit over Cut','Benefit over Fixed'],audit)
    path=table(['Links · input','Lost in folds','Exposed anywhere','Still in memory','Of total at listener'],energy)
    visit=table(['Links · position','Fold MSE [95%]','Gate','ReLU','Interaction benefit [95%]'],order)
    render(BASE,plot(4),dict(z=Z,s=records(),names=NAMES),other=plot(8),score=score,test=test,path=path,visit=visit)
if __name__=='__main__':main()
