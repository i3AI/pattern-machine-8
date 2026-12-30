from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
C=json.loads((BASE/'cue.json').read_text())
def fmt(v):return f"{v:.3f}"
def ci(u):return f"{u['mean']:+.3f} [{u['lo']:+.3f}, {u['hi']:+.3f}]"
def plot(d):
    title=f'Longer source · {d} links'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 510 304" role="img" width="510" height="304"><title>{title}. Mean squared change after flipping a selected reading</title><rect width="510" height="304" rx="9" fill="#e7efea"/><g font-family="Arial,sans-serif" fill="#122e38" font-size="15">'
    def line(x,y,u,v,c,w):return f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>'
    def txt(x,y,label,size=15,align='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{label}</text>'
    s+=txt(18,30,title,21)+txt(18,54,'Mean squared change in forecast')
    top=1.8 if d==4 else .3
    pos=lambda v:244-140*v/top
    for j in range(4):
        v=top*j/3;y=pos(v)
        s+=line(56,y,482,y,'#c1d2ce',1)+txt(46,y+5,f'{v:.1f}',14,'end')
    for j in range(10):s+=txt(67+45*j,265,j,14,'middle')
    for i,w in enumerate([2,6]):
        c=['#006e6a','#b84425'][i];x=20+i*197
        s+=line(x,78,x+20,78,c,4)+txt(x+31,83,f'Wait {w} ticks')
        a=np.array(Z[f'{d}-{w}']['effect'])[0,0,:,0]
        for j,v in enumerate(a):
            x=67+45*j+12*i-6;y=pos(v)
            s+=line(x,244,x,y,c,9)+f'<circle cx="{x}" cy="{y}" r="4.5" fill="{c}"/>'
            if j==w:s+=txt(x,y-11,fmt(v),14,'middle')
    return s+txt(265,291,'Extra ticks before the forecast',15,'middle')+'</g></svg>'
def records():
    samples=[];byseed=[]
    for k in range(12):
        row={}
        for d in (4,8):
            pair=[]
            for o in (0,1):
                a=load(4*k+2*(d==8)+o);pair.append(a)
                samples.append(dict(t=a['t'].tolist(),x=a['x'].tolist(),y=a['y'].tolist(),p=a['p'].transpose(1,2,0).tolist(),bank=a['inputs'].tolist()))
            for w in (2,6):
                data=[]
                for o,a in enumerate(pair):
                    data.append(np.mean([a['flip'][:,CUT[j+1]-32:CUT[j+1]].astype(float).mean(1) for j in visits(o,str(w))],0))
                row[f'{d}-{w}']=np.mean(data,0).tolist()
        byseed.append(row)
    return samples,byseed
def main():
    rows=[];cue=[];checks=[]
    for k in C:
        label=k.replace('-',' + ');v=Z[k];a=v['late'];w=C[k]
        rows.append([label,*[fmt(a['mse'][i]) for i in [0,2,3,6,9]],ci(a['diff'][3]),f"{100*a['error'][0]:.1f}%"])
        cue.append([label,ci(w['effect'][0][0]),ci(w['effect'][0][1]),ci(w['effect'][2][1]),ci(w['contrast'][0])])
        checks.append([label,str(v['peaks'].count(int(k[-1])))+'/12',*[ci(g) for g in v['timing']]])
    s,b=records()
    score=table(['Links + wait','Probe','Adapt','Linear','Travel','Bank','Linear − Probe [95%]','Sign error'],rows)
    select=table(['Links + wait','Flip cue','Swap gate only','Adapt · gate only','Source sensitivity gap'],cue)
    timing=table(['Links + wait','Peak','Cost vs other wait','Cost vs unused','Peak over runner-up'],checks)
    switch=table(['Unit','Site restores','Blocks','Estimated','Same block','Next block','Harm next'],[[NAMES[m],str(v['choices']),str(v['blocks']),*[fmt(v[k]) for k in ['estimated','actual','future']],f"{v['harm']} / {v['eligible']}"] for m,v in zip(SELECT,Z['changes'])])
    render(BASE,plot(4),dict(z=Z,c=C,s=s,b=b,names=NAMES,flip=FLIP),other=plot(8),score=score,select=select,timing=timing,switch=switch)
if __name__=='__main__':main()
