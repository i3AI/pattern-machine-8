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
def plot(alt):
    s=svg('An arbitrary first choice can pay later' if alt else 'Cost across all enabled movements')
    legends=['Revised','Fair coin'] if alt else ['Revised','Fixed','Pair (069)']
    for j,(label,col) in enumerate(zip(legends,[teal,red,blue])):
        u=20+j*160
        s+=line(f'M{u} 58h22',col,4)+txt(u+28,63,label,16)
    if alt:
        y=lambda v:292-250*v
        x=lambda j:62+j*62
        for v in [0,.2,.4,.6,.8]:
            s+=line(f'M45 {y(v)}H518','#c5d0cc')+txt(34,y(v)+5,f'{v:g}',14,'end')
        for j in range(8):s+=txt(x(j),312,j+1,14,'middle')
        a=np.array(extra['Separate32']['profile'])[:,:,4]
        for vals,col in [(a[:,0],teal),(a[:,2:].mean(1),red)]:
            s+=line('M'+'L'.join(f'{x(j)} {y(v)}' for j,v in enumerate(vals)),col,3)
            for j,v in enumerate(vals):
                s+=f'<circle cx="{x(j)}" cy="{y(v)}" r="4" fill="{col}"/>'
        s+=txt(266,103,'Separate · 32 motors',16,'middle')+txt(270,335,'Tick after the handoff',15,'middle')
    else:
        x=lambda v:140+v*370
        for v in [0,.2,.4,.6,.8,1]:
            u=x(v)
            s+=line(f'M{u} 78V300','#bfcec9')+txt(u,318,f'{v:g}',14,'middle')
        for i,(key,label) in enumerate(cases.items()):
            y=104+56*i
            s+=txt(12,y+5,label)
            for j,(name,col) in enumerate(zip(['Revised','Fixed','Pair'],[teal,red,blue])):
                v,l,h=z[key]['BothActiveCost']['stats'][name][:3]
                t=y+(j-1)*14
                s+=line(f'M140 {t}H{x(v)}',col,9)+line(f'M{x(l)} {t}H{x(h)}M{x(l)} {t-4}v8M{x(h)} {t-4}v8',ink,1.5)
        s+=txt(325,338,'Mean cost per movement',14,'middle')
    return s+'</g></svg>'
def interval(q):
    return f'{q[0]:+.4f} [{q[1]:+.4f}, {q[2]:+.4f}]'
def main():
    return table(['Setting · motors','Revised','Prior − Revised','Fixed − Revised','Hard − Revised'],
        [[label,f'{z[k]["BothActiveCost"]["stats"]["Revised"][0]:.4f}',*[interval(z[k]['BothActiveCost']['diff'][m+'-Revised']) for m in ['Prior','Fixed','Hard']]] for k,label in cases.items()])
def hand():
    return table(['Setting · motors','Mean |link|','Own − Revised','Force − Revised','First tick, same state'],
        [[label,f"{np.abs(np.array(z[k]['links'])[:,0]).mean():.3f}",*[interval(z[k]['BothHandoffCost']['diff'][m+'-Revised']) for m in ['Own','Force']],interval(z[k]['BothFirstFork']['stats'])] for k,label in cases.items()])
def details():
    cols=['BothActiveCost','BothActiveError','BothFirstCost','BothHandoffCost','DriftSoloCost','RingSoloCost','DriftReturnCost','RingReturnCost','DriftLateCost','RingLateCost']
    return ''.join('<h3>'+label+'</h3>'+table(['Method','Active','MSE','First','Handoff','Drift solo','Ring solo','Drift back','Ring back','Drift late','Ring late'],
        [[m,*[f'{z[k][name]["stats"][m][0]:.4f}' for name in cols]] for m in NAMES]) for k,label in cases.items())
def diag():
    return table(['Setting · motors','Branch','First','Next seven','All eight','Change vs Revised','Effort','Separation'],
      [[label,m,*[f'{extra[k][name][m]["stats"][0]:.4f}' for name in ['First','Rest','Total']],
        interval(extra[k]['Total'][m+'-Revised']['stats']) if m!='Revised' else '—',
        *[f'{extra[k][name][m]["stats"][0]:.3f}' for name in ['Effort','Contrast']]]
        for k,label in cases.items() for m in ['Revised','Forced','Coin']])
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
                        own=float(.9*r['beliefs'][i,t-F-1,0]),post=r['beliefs'][i,t-F].tolist(),link=float(r['r'][i,0]),alt=altpanel.tolist(),fork=float(r['fork'][i,l]),
                        movement=np.linalg.norm(cmd,axis=1).tolist(),gear=int(sign[t])))
                arms.append(times)
            data.append(dict(seed=s,arms=arms))
    return dict(models=NAMES,cases=streams)
if __name__=='__main__':
    render(BASE,plot(False),collect(),alt=plot(True),main=main(),hand=hand(),details=details(),diag=diag())
