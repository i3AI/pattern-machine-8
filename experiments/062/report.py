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

from release import dest
extra=json.loads((BASE/'release.json').read_text())

def plot(idle=False):
    title='Savings over idling' if idle else 'Savings over fixed maps'
    s=svg(550,290,title)+txt(15,31,title,21)
    x=lambda v:181+(2680 if idle else 732)*v
    for tick in ([0,.025,.05,.075,.1] if idle else [0,.10,.20,.30,.4]):
        s+=line(f'M{x(tick)} 48V244','#83988d' if not tick else '#cad8d0')+txt(x(tick),264,f'{tick:g}',12,'middle')
    for j,(k,label) in enumerate(labels.items()):
        v,l,h=data[k]['cost']['Changed']['diff'][('Idle' if idle else 'Fixed')+'-Align'][:3]
        y=75+48*j
        s+=txt(10,y+5,label,14)+line(f'M{x(0)} {y}H{x(v)}',teal,16)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -5v10M{x(l)} {y-5}v10',ink,1.7)+txt(542,y+5,f'{v:+.4f}',14,'end')
    return s+'</g></svg>'

def curves():
    s=svg(1000,456,'Reader cost in 128-decision windows')
    for j,(k,label) in enumerate(labels.items()):
        x,y=45+j%2*497,184+j//2*226
        s+=txt(x,y-151,label,18)
        for i in range(3):
            pos=x+70+i*87.5
            s+=f'<rect x="{pos}" y="{y-135}" width="{87.5 if i<2 else 175}" height="135" fill="{["#eee8dd","#f5e3d1","#f6d8c0"][i]}"/>'
        for v in [.4,.5,.6,.7,.8,.9]:
            yy=y-(v-.35)*212
            s+=txt(x-6,yy+4,v,13,'end')+line(f'M{x} {yy}h420','#c2d3ce')
        for t in [1024,1536,2176,2816,3456,4096]:s+=txt(x+(t-1024)*420/3072,y+19,t,13,'middle')
        for i,col in [(6,ink),(1,rust),(8,blue),(0,teal)]:
            vals=(data[k]['cost']['curve'][i] if i<8 else extra[k]['cost']['curve'])[8:]
            assert min(vals)>.35 and max(vals)<.99
            pts=' '.join(f'{x+(t+.5)*420/24},{y-(v-.35)*212}' for t,v in enumerate(vals))
            dash='stroke-dasharray="5 3"' if i in (8,6) else ''
            s+=f'<polyline points="{pts}" stroke="{col}" fill="none" stroke-width="2.5" {dash}/>'
    return s+'</g></svg>'

def ci(q):
    return f'{q[0]:+.6f} [{q[1]:+.6f}, {q[2]:+.6f}]'
def results():
    return table(['Direction','Metric','Align','Fixed','Plain','Late','Off','Idle','Mirror','Idle − Align [95% interval]','Wins'],
     [[labels[k],m,*[f'{row["mean"][i]:.5f}' for i in ['Align','Fixed','Plain','Late','Off','Idle','Mirror']],ci(row['diff']['Idle-Align']),row['diff']['Idle-Align'][3]]
      for k,z in data.items() for m in METRICS[:3] for row in [z[m]['Changed']]])
def release_table():
    return table(['Direction','Metric','Align','Release','Release − Align [95% interval]','Wins'],
        [[labels[k],m,f"{data[k][m]['Changed']['mean']['Align']:.6f}",f"{q['mean']:.6f}",ci(q['diff']),q['diff'][3]]
        for k in labels for m in ('effect','cost','power') for q in [extra[k][m]['Changed']]])
def detail():
    out='<details><summary>Source costs by window</summary>'+table(['Direction',*PHASES],
        [[labels[k],*[ci(data[k]['source'][p]) for p in PHASES]] for k in labels])+'</details>'
    for met in METRICS:
        rows=[]
        for k in labels:
            for p in PHASES:rows.append([labels[k],p,*[f'{x:.6f}' for x in data[k][met][p]['mean'].values()],f"{extra[k][met][p]['mean']:.6f}"])
        out+='<details><summary>'+met+' · methods, intervals and windows</summary>'+table(['Direction','Window',*NAMES,'Release'],rows)
        out+=table(['Direction','Window','Difference','Mean [95% interval]','Wins','Median','Worst','Seed'],
            [[labels[k],p,key,ci(q),q[3],f'{q[4]:+.6f}',f'{q[5]:+.6f}',q[6]]
            for k in labels for p in PHASES for key,q in {**data[k][met][p]['diff'],'Release-Align':extra[k][met][p]['diff']}.items()])+'</details>'
    return out

def sample(seed,N,c):
    a=load(seed,N,c)
    with np.load(dest(seed,N,c)) as f:r=dict(f)
    rec=dict(change=a['change'].tolist(),samples=[])
    for i,t in enumerate(TIMES):
        z={'goal':a['goal'][t].tolist(),'early':a['early'][:,i].tolist()}
        for name in ('action','y','cost','both','effect','power','msg','slope','base','plus','minus'):
            j=i if name in ('msg','slope','base','plus','minus') else t
            z[name]=np.concatenate([a[name][j],r[name][j][None]],axis=0).tolist()
        transformed=[]
        for j,W in enumerate([*a['coeff'][t//B],r['coeff'][t//B]]):
            v=np.einsum('ni,nij->nj',a['early'][:,i],W[:,1:])+W[:,0]
            np.testing.assert_allclose(v.mean(0),z['msg'][j if j<5 else 8],atol=1e-10)
            transformed.append(v.tolist())
        z['spoken']=transformed
        rec['samples'].append(z)
    return rec

records={c+str(N):{seed:sample(seed,N,c) for seed in SEEDS} for N in WIDTHS for c in CASES}
render(BASE,plot(),dict(labels=labels,names=NAMES+['Release'],times=TIMES,records=records),
       idle=plot(True),curves=curves(),release=release_table(),results=results(),details=detail())
