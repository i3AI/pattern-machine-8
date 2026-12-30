from score import *
from reports.notebook import render,table

data=json.loads((BASE/'summary.json').read_text())
names={c+str(n):c+' · '+str(n) for c in CASES for n in WIDTHS}
teal,red,ink,blue='#006e6a','#b84425','#122e38','#55768e'
def svg(w,h,title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{title}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{ink}">'
def text(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,color,width=1):
    return f'<path d="{path}" stroke="{color}" fill="none" stroke-width="{width}"/>'
def plot(m):
    title='Forecast error saved over History' if m=='forecast' else 'Action cost saved over History'
    a=svg(510,304,title)+text(14,29,title,19)
    step=5 if m=='forecast' else .1
    def x(v):return 261+36*v/step
    for i in range(-4,5,2):
        a+=line(f'M{x(i*step)} 46V255','#8ba499' if i==0 else '#d1dcd7')
        a+=text(x(i*step),281,f'{i*step:g}%',14,'middle')
    for j,(k,v) in enumerate(names.items()):
        y=71+j*52
        a+=text(12,y+5,v)
        for p,hue,off in [('Hidden',red,-9),('Late',teal,9)]:
            d=data[k]['Swap'][m][p]
            delta=100*d['diff']['History'][0]/d['mean']['History']
            a+=line(f'M261 {y+off}H{x(delta)}',hue,12)
            a+=text(500,y+off+5,f'{delta:+.2f}%',14,'end')
    return a+'</g></svg>'


def curve():
    a=svg(1000,416,'Actual error in 128-decision windows around the switch')
    for j,(key,name) in enumerate(names.items()):
        x=54+j%2*494
        y=167+j//2*206
        a+=text(x,y-138,name,18)
        a+=f'<rect x="{x+85}" y="{y-123}" width="340" height="123" fill="#f8e6d6"/>'
        for z in [0,.05,.1,.15]:
            yp=y-750*z
            a+=line(f'M{x} {yp}h425','#bbc9c2')+text(x-8,yp+4,f'{z:.2f}',13,'end')
        for i in range(0,21,4):
            a+=text(x+i*21.25,y+18,1536+128*i,13,'middle')
        for r,index,hue in [('Stable',0,blue),('Swap',5,ink),('Swap',0,red)]:
            vals=data[key][r]['forecast']['curve'][index][12:]
            pts=' '.join(f'{x+(i+.5)*21.25},{y-750*v}' for i,v in enumerate(vals))
            dash='stroke-dasharray="6 3"' if r=='Stable' else ''
            a+=f'<polyline points="{pts}" {dash} stroke="{hue}" stroke-width="2.5" fill="none"/>'
    return a+'</g></svg>'


def example(s,c,n,r):
    a=load(s,c,n,r)
    return [dict(time=t,goal=(.7*a['goal'][t]).tolist(),panel=a['panel'][t].tolist(),
                 cmd=a['cmd'][t].tolist(),act=a['act'][t].tolist(),
                 **{k:a[k][j].tolist() for k in ['history','previous','prevLevel','messages','pred','alt','out']})
            for j,t in enumerate(TIMES)]


def interval(a):
    v,l,h=a[:3]
    return f'{v:+.6f} [{l:+.6f}, {h:+.6f}]'
def row(a):
    return [interval(a),f'{a[3]}/20',f'{a[4]:+.6f}',f'{a[5]:+.6f}',a[6]]
def effects(r,periods):
    return table(['World','Measure','Window','Compared with','Other − Echo [95% interval]','Wins','Median','Worst','Seed'],
        [[title,m,p,i,*row(a)] for k,title in names.items() for m in METRICS for p in periods
          for i,a in data[k][r][m][p]['diff'].items()])
def stats(r):
    return table(['World','Measure','Window',*NAMES],
         [[title,m,p,*[f'{means[i]:.6f}' if i in means else '—' for i in NAMES]]
          for k,title in names.items() for m in METRICS for p in PHASES if p in data[k][r][m]
          for means in [data[k][r][m][p]['mean']]])
def penalties():
    return table(['World','Measure','Window','Model','Swap − Stable [95% interval]','Positive','Median','Minimum','Seed'],
         [[title,m,p,i,*row(a)] for k,title in names.items() for m in METRICS for p in PHASES
          for i,a in data[k]['penalty'][m+p].items()])
def main():
    return table(['World','Measure','Echo','History','History − Echo [95% interval]','Wins'],
        [[title,m,f"{a['mean']['Echo']:.6f}",f"{a['mean']['History']:.6f}",interval(b),f'{b[3]}/20']
         for k,title in names.items() for m in METRICS for a in [data[k]['Swap'][m]['Late']] for b in [a['diff']['History']]])
def twin():
    return table(['World','Swap · Echo','Swap · Idle','Twin · Echo','Twin · Idle'],
       [[title,*[f"{data[k][r]['cost']['Late']['mean'][m]:.5f}" for r in ['Swap','Twin'] for m in ['Echo','Idle']]]
         for k,title in names.items()])

payload={c+str(n):{s:{r:example(s,c,n,r) for r in REGIMES} for s in SEEDS} for c in CASES for n in WIDTHS}
render(BASE,plot('forecast'),dict(names=NAMES,labels=names,records=payload),costPlot=plot('cost'),trace=curve(),
       main=main(),twin=twin(),penalties=penalties(),**{r:stats(r)+effects(r,PHASES if r!='Twin' else list(PHASES)[1:]) for r in REGIMES+['Twin']})
