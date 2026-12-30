from score import *
from reports.notebook import render,table
z=json.loads((BASE/'summary.json').read_text())
cases={c+str(d):f'{c} · {d}' for d,c in JOBS}
ink,teal,red,blue='#122e38','#006e6a','#b84425','#536f94'
def svg(title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 346" width="540" height="346" role="img"><title>{title}</title><rect width="540" height="346" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'+txt(18,31,title,20)
def txt(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,col,width=1):
    return f'<path d="{path}" stroke="{col}" stroke-width="{width}" fill="none"/>'
extra=json.loads((BASE/'extra.json').read_text())
def plot(alternative):
    title='When the message loses its signal' if alternative else 'Cost saved by using the other controller'
    legends=['Own movements','Practice replay'] if alternative else ['Whole trajectories','Same state']
    s=svg(title)
    for j,(m,col) in enumerate(zip(legends,[teal,red])):
        a=16+250*j
        s+=line(f'M{a} 57h22',col,6)+txt(a+29,62,m,16)
    if alternative:
        low,high=0,1.05
        ticks=[0,.25,.5,.75,1]
    else:
        low,high=-.12,.08
        ticks=[-.12,-.08,-.04,0,.04,.08]
    x=lambda v:139+(v-low)*368/(high-low)
    for v in ticks:
        u=x(v)
        s+=line(f'M{u} 78V301',ink if v==0 else '#bfcec9')+txt(u,320,f'{v:g}',14,'middle')
    for i,(k,label) in enumerate(cases.items()):
        y=104+56*i
        if alternative:
            body=['Drift','Ring'][i%2];p=[12,32][i//2]
            label=f'{body} · {p}'
            q=extra['Shared'+str(p)]
            pair=[q[body+m]['stats'] for m in ['Signal','RandomSignal']]
        else:pair=[z[k]['BothHandoffCost']['diff']['Local-Peer'],z[k]['BothHandoffFork']['stats']]
        s+=txt(12,y+6,label,15)
        for j,(st,col) in enumerate(zip(pair,[teal,red])):
            v,l,h=st[:3];b=y+(j-.5)*16
            s+=line(f'M{x(0)} {b}H{x(v)}',col,10)+line(f'M{x(l)} {b}H{x(h)}M{x(l)} {b-4}v8M{x(h)} {b-4}v8',ink,1.5)
    return s+txt(320,340,'Mean signed response' if alternative else 'Local cost minus peer cost',13,'middle')+'</g></svg>'
def diff(q):
    a,l,h=q[:3];return f'{a:+.4f} [{l:+.4f}, {h:+.4f}]'
def main():
    return table(['Setting · motors','Peer','Local','Whole paths [95%]','Same state [95%]'],
        [[label,*[f'{z[k]["BothHandoffCost"]["stats"][m][0]:.4f}' for m in NAMES[:2]],
          diff(z[k]['BothHandoffCost']['diff']['Local-Peer']),diff(z[k]['BothHandoffFork']['stats'])] for k,label in cases.items()])
def details():
    keys=['BothHandoffCost','BothHandoffError','BothFirstCost','BothLaterCost','DriftSoloCost','RingSoloCost','DriftReturnCost','RingReturnCost']
    return ''.join('<h3>'+label+'</h3>'+table(['Method','Handoff','Panel MSE','First tick','Later','Drift solo','Ring solo','Drift return','Ring return'],
        [[m,*[f'{z[k][name]["stats"][m][0]:.4f}' for name in keys]] for m in NAMES]) for k,label in cases.items())
def diag():
    return table(['Setting · motors','Body','Energy','Practice','Signal','Replay signal','Actual cost','Replay cost','Sign cost'],
      [[label,body,*[f'{extra[k][body+name]["stats"][0]:.4f}' for name in ['Effort','Practice','Signal','RandomSignal','Cost','RandomCost','SignCost']]]
       for k,label in cases.items() for body in ['Drift','Ring']])
def collect():
    streams={}
    for p,c in JOBS:
        data=streams[c+str(p)]=[]
        for s in SEEDS:
            r=load(s,p,c)
            arms=[]
            for i in range(2):
                a=draw(s,p,i)
                sign=draw(s,p,0)['sign'] if c=='Shared' else a['sign']
                times=[]
                for j,t in enumerate(TICKS):
                    l=t-G
                    if t<H and (l//32)%2!=i:continue
                    alt=r['altcmd'][i,j]
                    cmd=r['cmd'][i,l]
                    altpanel=r['y'][i,j,0]+(alt-cmd[0])@a['motors'][1 if sign[t]>0 else 2]@a['panel']
                    np.testing.assert_allclose(((altpanel-a['goal'][l])**2).mean()+alt@alt/160,r['fork'][i,l])
                    times.append(dict(t=int(t),goal=a['goal'][l].tolist(),x=r['x'][i,j].tolist(),y=r['y'][i,j].tolist(),
                        pred=r['pred'][i,j].tolist(),cost=r['loss'][i,l,:,0].tolist(),used=r['context'][i,l].tolist(),
                        own=float(r['local'][i,j,0,0]),alt=altpanel.tolist(),fork=float(r['fork'][i,l]),
                        movement=np.linalg.norm(cmd,axis=1).tolist(),gear=int(sign[t])))
                arms.append(times)
            data.append(dict(seed=s,arms=arms))
    return dict(models=NAMES,cases=streams)
if __name__=='__main__':
    render(BASE,plot(False),collect(),alt=plot(True),main=main(),details=details(),diag=diag())
