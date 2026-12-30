from score import *
from reports.notebook import render,table
z=json.loads((BASE/'summary.json').read_text())
d=json.loads((BASE/'attribution.json').read_text())
def ci(u):return f"{u['mean']:+.2f} [{u['lo']:+.2f}, {u['hi']:+.2f}]"
def plot(early):
    title='Before feedback' if not early else 'After one block of feedback'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 510 308" role="img" width="510" height="308"><title>{title} · percent of Private error saved</title><rect width="510" height="308" rx="9" fill="#e7efea"/><g font-family="Arial,sans-serif" fill="#122e38" font-size="15">'
    def line(x,y,u,v,c,w):return f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>'
    def txt(x,y,label,size=15,align='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{label}</text>'
    s+=txt(18,30,title,21)+txt(18,55,'Distant listener · % of error saved')
    at=lambda x:220+3.45*x
    for t in range(-20,61,20):
        x=at(t)
        s+=line(x,70,x,271,'#c6d8d4' if t else '#64847c',1)+txt(x,293,t,14,'middle')
    for j,i in enumerate([0,2,1,3,4,5,6]):
        y=84+29*j
        v=z['Returns']['early' if early else 'first']['gains'][i]
        lo,mid,hi=[at(v[k]) for k in ['lo','mean','hi']]
        c='#006e6a' if i==0 else '#b14823' if i==5 else '#486570'
        s+=txt(15,y+5,NAMES[i])+line(lo,y,hi,y,c,3)+f'<circle cx="{mid}" cy="{y}" r="5" fill="{c}"/>'
        s+=txt(499,y+5,f"{v['mean']:+.1f}",14,'end')
    return s+'</g></svg>'
def case(i):
    a=load(i)
    changes=[]
    for b in np.where(a['stats'][0,:,6]>0)[0]:
        p=a['pick'][0,b]
        v=a['stats'][0,b]
        changes.append(dict(b=int(b),date=p[:,0].astype(int).tolist(),val=v[3:6].tolist()+[a['stats'][0,b+1,1].item()]))
    return dict(t=a['t'].tolist(),x=a['x'].tolist(),y=a['y'].tolist(),p=a['p'].transpose(1,2,0).tolist(),changes=changes)
def main():
    entries=[('First exposures','First','all'),('Return · first block','Returns','first'),('Return · blocks 2–8','Returns','early'),('Return · last 16','Returns','late'),('A and B · blocks 2–8','A+B','early'),('C · blocks 2–8','C','early'),('Short · returns','Short','all'),('Ring · returns','Ring','all'),('Text · all','Text','all'),('Handwriting · all','Ink','all')]
    scores=table(['Forecast','Full savings % [95%]','Adapt %','Joint %','Full − Adapt · points [95%]'],[[label,ci(v['gains'][0]),*[f"{v['gains'][i]['mean']:+.2f}" for i in (5,6)],ci(v['diff'][5])] for label,key,w in entries for v in [z[key][w]]])
    attr=table(['Restore','All','After controlled','After raw','MSE above Full [95%]'],[[label,*[f"{d[k]['mse'][j]:.4f}" for k in ('all','controlled','raw')],ci(d['all']['vs'][j])] for j,label in enumerate(['No one','Listener only','Other sites only','Full choices','Single snapshot'])])
    diag=table(['When chosen','Blocks','Choices','Earlier visit','Predicted','One site at a time','Together','Next block'],[[lab,*map(str,[u['blocks'],u['sites'],u['earlier']]),*[f"{m['mean']*24/u['blocks']:.2f}" for m in u['mean']]] for lab,u in z['history'].items()])
    samples=[case(i) for i in range(24)]
    render(BASE,plot(True),dict(z=z,s=samples,names=NAMES,cut=CUT.tolist(),vis=VIS),before=plot(False),scores=scores,attr=attr,diag=diag)
if __name__=='__main__':main()
