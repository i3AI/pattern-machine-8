from score import *
from reports.notebook import render,table
data=json.loads((BASE/'summary.json').read_text())
labels={c+str(d):f'{c} → {CASES[1-i]} · {d}' for d in WIDTHS for i,c in enumerate(CASES)}
ink,teal,rust,blue='#122e38','#006e6a','#b84425','#55768e'

def svg(w,h,label):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{label}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'
def txt(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(d,color,width=1):
    return f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none"/>'

def plot(second=False):
    title='After the new sensors arrive' if second else 'Before the new sensors arrive'
    phase='Second' if second else 'First'
    s=svg(550,290,title)+txt(15,31,title,21)
    x=lambda v:206+585*v
    for tick in [-.05,0,.1,.2,.3,.4]:
        s+=line(f'M{x(tick)} 48V244','#83988d' if not tick else '#cad8d0')+txt(x(tick),264,f'{tick:g}',12,'middle')
    for j,(k,label) in enumerate(labels.items()):
        v,l,h=data[k]['cost'][phase]['diff']['Raw-Find'][:3]
        y=75+48*j
        s+=txt(10,y+5,label,14)+line(f'M{x(0)} {y}H{x(v)}',teal,16)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -5v10M{x(l)} {y-5}v10',ink,1.7)+txt(542,y+5,f'{v:+.4f}',14,'end')
    return s+'</g></svg>'

def curves():
    s=svg(1000,436,'Reader cost after losing the original source, 64 decisions per point')
    for j,(k,label) in enumerate(labels.items()):
        x,y=45+j%2*497,175+j//2*216
        s+=txt(x,y-144,label,18)+f'<rect x="{x+210}" y="{y-130}" width="210" height="130" fill="#f6dfcb"/>'
        for v in [.2,.4,.6,.8,1.]:
            yy=y-(v-.18)*135
            s+=txt(x-6,yy+4,v,13,'end')+line(f'M{x} {yy}h420','#c2d3ce')
        for i in range(5):s+=txt(x+i*105,y+19,H+256*i,13,'middle')
        for i,col in [(6,ink),(8,rust),(7,blue),(0,teal)]:
            vals=data[k]['cost']['curve'][i]
            assert min(vals)>.18 and max(vals)<1.13
            pts=' '.join(f'{x+(t+.5)*420/16},{y-(v-.18)*135}' for t,v in enumerate(vals))
            dash='stroke-dasharray="5 3"' if i in (7,6) else ''
            s+=f'<polyline points="{pts}" stroke="{col}" fill="none" stroke-width="2.5" {dash}/>'
    return s+'</g></svg>'

def ci(q):
    return f'{q[0]:+.6f} [{q[1]:+.6f}, {q[2]:+.6f}]'
def results():
    return table(['Direction','Loss','Find','Off','Idle','Raw','Project','Stay','Raw − Find [95% interval]'],
     [[labels[k],m,*[f'{row["mean"][i]:.5f}' for i in ['Find','Off','Idle','Raw','Project','Stay']],ci(row['diff']['Raw-Find'])]
      for k,z in data.items() for m in METRICS for row in [z[m]['All']]])
def selection():
    return table(['Direction','Visits each','Find','Raw','Project','Find above chance [95% interval]'],
     [[labels[k],(H-G)//int(k[5:]),*[str(z[n]['related'])+'/16' for n in ('Find','Raw','Project')],ci(z['Find']['excess'])] for k,z in data.items()])
def detail():
    out=''
    for met in METRICS:
        rows=[]
        for k in labels:
            for p in PHASES:rows.append([labels[k],p,*[f'{x:.6f}' for x in data[k][met][p]['mean'].values()]])
        out+='<details><summary>'+met+' · every method, interval and window</summary>'+table(['Direction','Window',*NAMES],rows)
        out+=table(['Direction','Window','Difference','Mean [95% interval]','Wins','Median','Worst','Seed'],
            [[labels[k],p,key,ci(q),q[3],f'{q[4]:+.6f}',f'{q[5]:+.6f}',q[6]]
            for k in labels for p in PHASES for key,q in data[k][met][p]['diff'].items()])+'</details>'
    return out

def sample(seed,N,c):
    a=load(seed,N,c)
    r={k:a[k].tolist() for k in ['true','foil','draw','pick','source','loss']}
    examples=[]
    for i,t in enumerate(TIMES):
        z={k:a[k][t].tolist() for k in ('goal','action','y','cost','effect','both')}
        z.update({k:a[k][i].tolist() for k in ('msg','base','slope','plus','minus','state')})
        inputs=[]
        for j,u in enumerate(a['source']):
            if j in (5,6):val=np.zeros(6)
            elif j in (8,9):
                val=np.r_[a['past'][u+1,i],a['raw'][u+1,i]*a['mask'][u+1,i]]
                if j==9:val=val@a['projection']
            else:val=a['previous' if j==3 else 'early'][u+1,i]
            inputs.append(val.tolist())
        z['inputs']=inputs
        examples.append(z)
    r['samples']=examples
    return r
records={c+str(N):{seed:sample(seed,N,c) for seed in SEEDS} for N in WIDTHS for c in CASES}
render(BASE,plot(True),dict(labels=labels,names=NAMES,times=TIMES,records=records),first=plot(),curves=curves(),
       selections=selection(),results=results(),details=detail())
