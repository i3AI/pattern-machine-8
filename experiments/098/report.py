from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
M=json.loads((BASE/'mixture.json').read_text())
def fmt(v):return f"{v:.3f}"
def ci(u):return f"{u['mean']:+.3f} [{u['lo']:+.3f}, {u['hi']:+.3f}]"
def plot(which):
    title=['Who made the forecast?','Which sites mattered?'][which]
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 510 304" role="img" width="510" height="304"><title>{title} Mean squared error</title><rect width="510" height="304" rx="9" fill="#e7efea"/><g font-family="Arial,sans-serif" fill="#122e38" font-size="15">'
    def line(x,y,u,v,c,w):return f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>'
    def txt(x,y,label,size=15,align='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{label}</text>'
    s+=txt(18,30,title,21)+txt(18,54,'Held segment · mean squared error')
    at=lambda x:110+200*x
    for t in [.5,1,1.5]:
        x=at(t)
        s+=line(x,70,x,268,'#c6d8d4' if t!=1 else '#64847c',1)+txt(x,290,t,14,'middle')
    for j,i in enumerate([[0,3,4,1,5,12,13],[0,6,7,8,9,10,11]][which]):
        y=84+29*j
        v=Z['all']['zero'][i]
        lo,mid,hi=[at(1-v[k]) for k in ['hi','mean','lo']]
        c='#006e6a' if i==0 else '#b14823' if i in [6,7,8,13] else '#486570'
        s+=txt(17,y+5,FORK[i])+line(lo,y,hi,y,c,3)+f'<circle cx="{mid}" cy="{y}" r="5" fill="{c}"/>'
        s+=txt(499,y+5,fmt(1-v['mean']),14,'end')
    return s+'</g></svg>'
def case(i):
    r=load(i);f=read(i);y,need,_=target(i);x=world(*divmod(i,2))[0]
    p=f['p'];loss=(p[:,HOLD]-y[HOLD])**2
    u=512+np.argmax(loss[6]-loss[0]);v=512+np.argmax(loss[7]-loss[0])
    t=np.array([u,v,512+loss[0].argmax(),512+np.argmax(loss[0]-loss[4]),512,1023,1535,2046,
        *[np.where(need[HOLD]==b)[0][0]+512 for b in (True,False)]])
    return dict(t=t.tolist(),x=x[A+t,0].tolist(),inputs=r['inp'][t].tolist(),target=y[t].tolist(),pol=int(r['pol'][0]),
        pred=p[:,t].T.tolist(),live=r['far'][:,t].T.tolist(),dates=r['dates'][f['choice'][:,0]].tolist(),
        pair=r['dates'][f['pair']].tolist(),err=loss.mean(1).tolist())
def main():
    labels=[('First visit · last 32','oneOld'),('Second · last 32','twoOld'),('00 · last 32','threeOld'),('11 · first block','one'),('11 · blocks 2–8','early'),('11 · blocks 9–32','late'),('11 · all','allLive'),('Short · all 11','short'),('Familiar return · all','return')]
    live=table(['Visit','Full','Adapt','Joint','Private','Adapt − Full [95%]','Joint − Full [95%]'],[[label,*[fmt(z['mse'][i]) for i in [0,5,6,7]],ci(z['diff'][5]),ci(z['diff'][6])] for label,key in labels for z in [Z[key]]])
    att=table(['What changed','All','Uses x or y','Uses z','Excess vs Retrieve [95%]'],[[FORK[i],*[fmt(Z[k]['mse'][i]) for k in ['all','inner','third']],ci(Z['all']['diff'][i])] for i in [0,6,7,8,9,10,11]])
    mix=table(['Reader','MSE','Excess vs Retrieve [95%]'],[[s,fmt(M['mse'][j]),ci(M['diff'][j])] for j,s in enumerate(['Retrieve','All old outputs · first 512','Latest per context + entry · first 512','One snapshot · first 512','Fit · sees held answers'])])
    render(BASE,plot(0),dict(z=Z,names=NAMES,fork=FORK,s=[case(i) for i in range(48)],mixture=M),other=plot(1),live=live,att=att,mix=mix)
if __name__=='__main__':main()
