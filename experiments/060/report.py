from score import *
from reports.notebook import render,table
data=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'matched.json').read_text())
labels={c+str(d):f'{c} → {CASES[1-i]} · {d*2}' for d in WIDTHS for i,c in enumerate(CASES)}
ink,teal,rust,blue='#122e38','#006e6a','#b84425','#55768e'

def svg(w,h,label):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{label}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'
def txt(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(d,color,width=1):
    return f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none"/>'

def plot(pred=False):
    title='Predicting both signs' if pred else 'Reaching the requested level'
    s=svg(540,285,title)+txt(16,31,title,21)
    x=(lambda v:293+3550*v) if pred else (lambda v:164+1010*v)
    for tick in ([-.03,-.015,0,.015,.03,.045] if pred else [0,.06,.12,.18,.24,.30]):
        s+=line(f'M{x(tick)} 48V244','#83988d' if not tick else '#cad8d0')+txt(x(tick),264,f'{tick:g}',12,'middle')
    for j,(k,label) in enumerate(labels.items()):
        v,l,h=data[k]['Receiver'+('both' if pred else 'cost')]['Hidden']['diff'][('Silent' if pred else 'Idle')+'-Separate'][:3]
        y=75+48*j
        s+=txt(12,y+5,label,14)+line(f'M{x(0)} {y}H{x(v)}',teal if v>0 else rust,16)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -5v10M{x(l)} {y-5}v10',ink,1.7)+txt(529,y+5,f'{v:+.4f}',14,'end')
    return s+'</g></svg>'

def curves():
    s=svg(1000,436,'Receiver cost through the full trajectory, 128 decisions per point')
    for j,(k,label) in enumerate(labels.items()):
        x,y=45+j%2*497,175+j//2*216
        s+=txt(x,y-144,label,18)+f'<rect x="{x+210}" y="{y-130}" width="210" height="130" fill="#f6dfcb"/>'
        for v in [.2,.4,.6,.8,1.]:
            yy=y-(v-.18)*145
            s+=txt(x-6,yy+4,v,13,'end')+line(f'M{x} {yy}h420','#c2d3ce')
        for i in range(5):s+=txt(x+i*105,y+19,1024*i,13,'middle')
        for i,col in [(5,ink),(4,rust),(3,blue),(1,teal)]:
            vals=data[k]['Receivercost']['curve'][i]
            assert min(vals)>.18 and max(vals)<1.08
            pts=' '.join(f'{x+(t+.5)*420/32},{y-(v-.18)*145}' for t,v in enumerate(vals))
            dash='stroke-dasharray="5 3"' if i in (4,5) else ''
            s+=f'<polyline points="{pts}" stroke="{col}" fill="none" stroke-width="2.5" {dash}/>'
    return s+'</g></svg>'

def ci(q):
    return f'{q[0]:+.6f} [{q[1]:+.6f}, {q[2]:+.6f}]'
def meanrow(m):
    return [f'{m[i]:.5f}' for i in NAMES]
def results():
    return table(['Direction','Loss',*NAMES[:-1]],[[labels[k],t,*meanrow(z[r]['Hidden']['mean'])[:-1]]
        for k,z in data.items() for t,r in [('Teacher cost','Sendercost'),('Reader cost','Receivercost'),
                                            ('Reader ±','Receiverboth'),('Reader effect','Receivereffect')]])
def diagnostic():
    return table(['Direction','Midpoint','Effect','Effect if muted','Matched savings [95% interval]','Wins'],
        [[labels[k],*[f'{x:.5f}' for x in q['mean'][:3]],ci(q['diff']),q['diff'][3]] for k in labels for q in [diag[k]['Separate']]])
def detail(role):
    out=''
    for met in METRICS:
        rows=[]
        for k in labels:
            t=data[k][role+met]
            for p in PHASES:rows.append([labels[k],p,*meanrow(t[p]['mean'])])
        out+='<details><summary>'+role+' · '+met+'</summary>'+table(['Direction','Window',*NAMES],rows)
        out+=table(['Direction','Window','Difference','Mean [95% interval]','Wins','Median','Worst','Seed'],
            [[labels[k],p,key,ci(q),q[3],f'{q[4]:+.6f}',f'{q[5]:+.6f}',q[6]]
            for k in labels for p in PHASES for key,q in data[k][role+met][p]['diff'].items()])+'</details>'
    return out

def sample(seed,d,c):
    a=load(seed,d,c)
    rec=[]
    for i,t in enumerate(TIMES):
        z={k:a[k][:,t].tolist() for k in ('goal','act','greedy','y','cost','both')}
        z.update({k:a[k][:,i].tolist() for k in ('base','slope','previous','plus','minus','start')})
        z.update({k:a[k][i].tolist() for k in ('mask','expected','x')})
        rec.append(z)
    return rec
records={c+str(d):{seed:sample(seed,d,c) for seed in SEEDS} for d in WIDTHS for c in CASES}
render(BASE,plot(),dict(labels=labels,names=NAMES,roles=ROLES,times=TIMES,models=MODEL,records=records),
       other=plot(True),curves=curves(),diag=diagnostic(),results=results(),details=detail('Sender')+detail('Receiver'))
