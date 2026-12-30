from score import *
from reports.notebook import render,table

data=json.loads((BASE/'summary.json').read_text())
labels={c+str(d):f'{c} → {CASES[1-i]} · {d*2}' for d in WIDTHS for i,c in enumerate(CASES)}
teal,red,ink,blue='#006e6a','#b84425','#122e38','#55768e'


def svg(w,h,title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{title}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{ink}">'
def text(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,color,width=1):
    return f'<path d="{path}" stroke="{color}" fill="none" stroke-width="{width}"/>'


def plot(flat=False):
    title='Savings over a single prediction fit' if flat else 'Savings over fresh readings alone'
    s=svg(555,306,title)+text(14,30,title,20)
    x=(lambda v:166+34900*v) if flat else (lambda v:333+1250*v)
    for z in ([0,.002,.004,.006,.008] if flat else [-.12,-.06,0,.06]):
        s+=line(f'M{x(z)} 48V255','#82958e' if z==0 else '#c3d2ce')+text(x(z),282,f'{z:g}',13,'middle')
    for j,(key,name) in enumerate(labels.items()):
        y=74+j*51
        s+=text(10,y+4,name,14)
        for phase,offset in ([('Late',0)] if flat else [('Early',-10),('Late',10)]):
            v,l,h=data[key]['Receivercost']['Change'][phase]['diff']['Flat' if flat else 'Now'][:3]
            yy=y+offset
            s+=line(f'M{x(0)} {yy}H{x(v)}',red if v<0 else teal,16 if flat else 12)
            s+=line(f'M{x(l)} {yy}H{x(h)}m0 -5v10M{x(l)} {yy-5}v10',ink,1.5)
            s+=text(545,yy+4,f'{v:+.5f}',14,'end')
    return s+'</g></svg>'


def trace():
    s=svg(1000,456,'Receiver action costs in 128-decision windows')
    for j,(key,name) in enumerate(labels.items()):
        x=47+j%2*495
        y=188+j//2*225
        s+=text(x,y-155,name,18)
        s+=f'<rect x="{x+84}" y="{y-138}" width="336" height="138" fill="#f6dfcb"/>'
        for v in [.4,.6,.8,1,1.2]:
            yy=y-(v-.32)*150
            s+=line(f'M{x} {yy}h420','#c2d3ce')+text(x-6,yy+4,v,13,'end')
        for i in range(6):s+=text(x+84*i,y+18,1536+512*i,13,'middle')
        for idx,color in [(4,red),(6,blue),(3,ink),(0,teal)]:
            vals=data[key]['Receivercost']['Change']['curve'][idx][12:]
            pts=' '.join(f'{x+(i+.5)*21},{y-(v-.32)*150:.2f}' for i,v in enumerate(vals))
            dash='stroke-dasharray="5 3"' if idx==6 else ''
            s+=f'<polyline points="{pts}" stroke="{color}" stroke-width="2.6" fill="none" {dash}/>'
    return s+'</g></svg>'


def example(s,d,c,r):
    a=load(s,d,c,r)
    items=[]
    for j,t in enumerate(TIMES):
        item=dict(time=t,goal=a['goal'][:,t]*.7,cmd=a['cmd'][:,t],y=a['y'][:,t],act=a['act'][:,t],
                  x=a['x'][j],expected=a['expected'][j],mask=a['mask'][t],z=a['z'][j])
        item.update({k:a[k][:,j] for k in ['previous','base','slope','pred','alt','out']})
        items.append({k:v.tolist() if hasattr(v,'tolist') else v for k,v in item.items()})
    return items


def ci(v):
    return f'{v[0]:+.6f} [{v[1]:+.6f}, {v[2]:+.6f}]'
def report_stat(v):
    return [ci(v),f'{v[3]}/20',f'{v[4]:+.6f}',f'{v[5]:+.6f}',v[6]]
def details(role,r):
    means=table(['Direction','Measure','Window',*NAMES],[[labels[k],m,p,*[f'{v[i]:.6f}' if i in v else '—' for i in NAMES]]
       for k,z in data.items() for m in METRICS for p in PHASES for v in [z[role+m][r][p]['mean']]])
    return means+table(['Direction','Measure','Window','Other','Other − Correct [95% interval]','Positive','Median','Worst','Seed'],
       [[labels[k],m,p,i,*report_stat(v)] for k,z in data.items() for m in METRICS for p in PHASES
           for i,v in z[role+m][r][p]['diff'].items()])
def interactions():
    return table(['Direction','Role','Measure','Window','Extra benefit over Old [95% interval]','Positive','Median','Worst','Seed'],
       [[labels[k],role,m,p,*report_stat(z[role+m][p])] for k,z in data.items() for role in ROLES for m in METRICS for p in PHASES])
def result():
    return table(['Direction','Measure','Correct','Flat','Add','Prior','Now','Full','Flat − Correct [95% interval]'],
        [[labels[k],m,*[f"{a['mean'][i]:.5f}" for i in ['Correct','Flat','Add','Prior','Now','Full']],ci(a['diff']['Flat'])]
        for k,z in data.items() for m in METRICS for a in [z['Receiver'+m]['Change']['Late']]])
def compare():
    return table(['Direction','Timing','Condition','Correct','Old','Direct','Idle','Old − Correct [95% interval]'],
        [[labels[k],p,r,*[f"{a['mean'][i]:.5f}" for i in ['Correct','Old','Direct','Idle']],ci(a['diff']['Old'])]
        for k,z in data.items() for p in ['Early','Late'] for r in REGIMES for a in [z['Receivercost'][r][p]]])


records={c+str(d):{s:{r:example(s,d,c,r) for r in REGIMES} for s in SEEDS} for d in WIDTHS for c in CASES}
render(BASE,plot(),dict(names=NAMES,labels=labels,records=records),flat=plot(True),trace=trace(),compare=compare(),
       result=result(),interaction=interactions(),**{role+r:details(role,r) for role in ROLES for r in REGIMES})
