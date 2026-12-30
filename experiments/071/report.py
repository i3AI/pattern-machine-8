from diagnose import *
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
    if alt:
        s=svg('What did learning cost over a lifetime?')
        x=lambda v:283+v*940
        for v in [-.2,-.1,0,.1,.2]:
            s+=line(f'M{x(v)} 74V296',ink if v==0 else '#bacbc6')+txt(x(v),316,f'{v:g}',14,'middle')
        s+=txt(155,58,'Earn cheaper',16,'middle')+txt(396,58,'Idle cheaper',16,'middle')
        for i,(key,label) in enumerate(cases.items()):
            a,l,h=extra[key]['Total']['stats'][:3]
            y=103+54*i
            s+=txt(20,y-16,label)+line(f'M{x(0)} {y}H{x(a)}',red if a>0 else teal,14)
            s+=line(f'M{x(l)} {y}H{x(h)}M{x(l)} {y-5}v10M{x(h)} {y-5}v10',ink,1.8)
        return s+txt(283,337,'Mean cost above inaction per step',14,'middle')+'</g></svg>'
    s=svg('First encounters were expensive')
    a=np.array(extra['Drift36']['curve'])[:,:,0,0]
    x=lambda i:52+29.5*i
    y=lambda v:289-20*v
    for i in range(0,11,2):
        s+=line(f'M52 {y(i)}H524','#bdcdc8')+txt(38,y(i)+4,i,14,'end')
    for t in [0,32,64,96,128]:s+=txt(x(t/8),310,t,14,'middle')
    for j,(label,col) in enumerate(zip(['New response','Returning response'],[red,teal])):
        u=25+j*219
        s+=line(f'M{u} 59h20',col,4)+txt(u+28,65,label,16)
        s+=line('M'+'L'.join(f'{x(i+.5)} {y(v)}' for i,v in enumerate(a[j])),col,3)
        for i,v in enumerate(a[j]):s+=f'<circle cx="{x(i+.5)}" cy="{y(v)}" r="3.2" fill="{col}"/>'
    return s+txt(383,126,'Drift · 36 motors',16,'middle')+txt(284,335,'Steps since the response changed',15,'middle')+'</g></svg>'
def diff(q):
    return f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'
def avg(k,w,m='Earn'):return f"{z[k][w+'Cost']['stats'][m][0]:.3f}"
def windows_table():
    return table(['Law · motors','New, first 32','New, last 128','Back, first 32','Recent on return¹','Back, last 128','A, last 128','First on A²'],
        [[label,avg(k,'NewEarly'),avg(k,'NewLate'),avg(k,'OtherEarly'),avg(k,'OtherEarly','Recent'),avg(k,'OtherLate'),avg(k,'ALate'),avg(k,'ALate','First')] for k,label in cases.items()])
def savings():
    return table(['Law · motors','Last − Earn','Recent − Earn','Same state','Clock − Earn, lifetime'],
        [[label,*[diff(z[k]['OtherEarlyCost']['diff'][m+'-Earn']) for m in ('Last','Recent')],diff(z[k]['OtherEarlyFork']['stats']),diff(z[k]['LifetimeCost']['diff']['Clock-Earn'])] for k,label in cases.items()])
def all_values():
    return ''.join('<h3>'+label+'</h3>'+table(['Method','Lifetime','Forecast MSE','Original','New start','New late','A start','A late','Other start','Other late','Final A'],
        [[m,avg(k,'Lifetime',m),f"{z[k]['LifetimeError']['stats'][m][0]:.4f}",*[avg(k,w,m) for w in ('Original','NewEarly','NewLate','AEarly','ALate','OtherEarly','OtherLate','Final')]] for m in NAMES]) for k,label in cases.items())
def diagnosis():
    return table(['Law · motors','New starts','Rest of new visits','Familiar','Total [95%]','Fully matched','A from practice'],
        [[label,*[f"{extra[k][m]['stats'][0]:+.4f}" for m in ['Early','Rest','Familiar']],diff(extra[k]['Total']['stats']),*[f"{extra[k][m]['stats'][0]:.1%}" for m in ['Match','Original']]] for k,label in cases.items()])
def counts():
    return table(['Law · motors','Retained width','All saves',*[f'{i+1} · {"ABCD"[n]}' for i,n in enumerate(ORDER)]],
        [[label,f"{np.mean(z[k]['width']):.2f}",f"{np.array(z[k]['admissions'])[:,:,0].sum(1).mean():.2f}",*[f'{v:.2f}' for v in np.mean(z[k]['admissions'],0)[:,0]]] for k,label in cases.items()])
def collect():
    streams={}
    for p,c in JOBS:
        data=streams[c+str(p)]=[]
        for seed in SEEDS:
            r=load(seed,p,c)
            a=draw(seed,p);origin=origins(r)
            steps=[]
            commands=r['cmd'][r['ticks']] if 'cmd' in r else r['example_cmd']
            for j,t in enumerate(r['ticks']):
                visit=int(np.searchsorted(r['limits'],t,side='right')-1)
                assert r['limits'][visit]<=t<r['limits'][visit+1]
                np.testing.assert_allclose(np.mean((r['alt'][j]-a['goal'][t])**2)+.05*np.mean(r['altcmd'][j]**2)*p/a['goal'].shape[-1],r['fork'][t])
                steps.append(dict(t=int(t),visit=visit,offset=int(t-r['limits'][visit]),letter='ABCD'[a['setting'][t]],
                    x=r['x'][j].tolist(),pred=r['pred'][j].tolist(),y=r['y'][j].tolist(),goal=a['goal'][t].tolist(),
                    slot=r['selected'][t].tolist(),origin=int(origin[t]),prob=r['prob'][j,0].tolist(),
                    cost=r['loss'][t,:,0].tolist(),movement=np.linalg.norm(commands[j],axis=1).tolist(),
                    alt=r['alt'][j].tolist(),fork=float(r['fork'][t])))
            data.append(dict(seed=seed,steps=steps))
    return dict(models=NAMES,cases=streams)
if __name__=='__main__':
    render(BASE,plot(False),collect(),alt=plot(True),main=windows_table(),results=savings(),diag=diagnosis(),details=all_values(),counts=counts())
