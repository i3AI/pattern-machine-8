from score import *
from reports.notebook import render,table

data=json.loads((BASE/'summary.json').read_text())
teal='#006e6a'
red='#b84425'
blue='#56758b'
ink='#122e38'
names={c+r:f'{c} → {process(c,r,G)}' for c in CASES for r in REGIMES}
def svg(w,h,title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{title}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{ink}">'
def label(x,y,t,anchor='start',size=15):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,color,width=1):
    return f'<path d="{path}" stroke="{color}" fill="none" stroke-width="{width}"/>'
def plot(fast=False):
    title='Next-tick error saved by feedback' if fast else 'Panel cost saved over idling'
    s=svg(540,292,title)+label(16,30,title,size=19)
    x=(lambda v:296+3300*v) if fast else (lambda v:151+1340*v)
    for v in ([-.04,-.02,0,.02,.04] if fast else [0,.05,.10,.15,.20]):
        s+=line(f'M{x(v)} 51V246','#778c84' if not v else '#cad9d3')+label(x(v),270,f'{v:.0%}' if fast else f'{v:.2f}','middle',14)
    for j,(k,name) in enumerate(names.items()):
        d=data[k]['Elate']
        v,l,h=(d['fast']['savings'] if fast else d['diff']['Idle-Bridge'])[:3]
        y=77+47*j
        s+=label(12,y+5,name)+line(f'M{x(0)} {y}H{x(v)}',teal if v>=0 else red,17)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -6v12M{x(l)} {y-6}v12',ink,1.6)+label(529,y+5,f'{v:+.2%}' if fast else f'{v:+.4f}','end')
    return s+'</g></svg>'


def trace():
    s=svg(992,475,'Panel cost by 128-decision window')
    for i,(key,title) in enumerate(names.items()):
        x=47+i%2*490
        y=194+i//2*237
        s+=label(x,y-170,title,size=19)
        s+=f'<rect x="{x+156}" y="{y-147}" width="208" height="147" fill="#f6dfcb"/>'
        for v in [.35,.55,.75]:
            pos=y-300*(v-.3)
            s+=line(f'M{x} {pos}h416','#bacac3')+label(x-6,pos+4,v,'end',13)
        for j,(t,b) in enumerate([(0,'A'),(1536,'B'),(2048,'C'),(2560,'D'),(3072,'E'),(3584,'E')]):
            pos=x+t/4096*416
            s+=line(f'M{pos} {y-147}V{y}','#c0c8c4')+label(pos+(78 if not j else 26),y-153,b,'middle',13)
        for k in [0,G,2560,R,D]:s+=label(x+416*k/D,y+10,k,'middle',13)
        for k,color in [(4,red),(5,'#61776c'),(1,blue),(0,teal)]:
            pts=' '.join(f'{x+(t+.5)*13},{y-300*(z-.3):.2f}' for t,z in enumerate(data[key]['curve'][k]))
            s+=f'<polyline points="{pts}" stroke="{color}" stroke-width="2.3" fill="none" stroke-dasharray="{"5 3" if k==1 else "none"}"/>'
    return s+'</g></svg>'


def example(s,c,r):
    a=load(s,c,r)
    f=audit(s,c,r)
    moments=[]
    for j,t in enumerate(TIMES):
        row=dict(previous=a['code'][t-1,0],time=t,goal=a['goal'][t]*.7,state=a['states'][j],fast=f['sample'][j],
                 tick=f['observed'][j],last=f['last'][j],level=f['level'][j],bank='ABCDE'[bank(t)],
                 chosen=a['chosen'][t],explore=bool(a['explore'][t]))
        row.update({k:a[k][t] for k in ['act','pred','out','code']})
        moments.append({k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in row.items()})
    return dict(moments=moments,probe=np.square(a['probeOut'][0].astype(float)-SIGNS[:,None]).mean(2).tolist())


def ci(v,scale=1,digits=4):return f'{scale*v[0]:+.{digits}f} [{scale*v[1]:+.{digits}f}, {scale*v[2]:+.{digits}f}]'
def val(v):return f'{v[0]:.4f}'
def comp(periods):
    return table(['Process','Period','Difference','Mean [95% interval]','Wins','Median','Worst','Seed'],
     [[title,p,k.replace('-',' − '),ci(v,1,5),f'{v[3]}/20',f'{v[4]:+.4f}',f'{v[5]:+.4f}',v[6]]
      for key,title in names.items() for p in periods for k,v in data[key][p]['diff'].items()])


main=table(['Process','Bridge','Copy','RandomCode','Broken','Raw','Direct','Idle','Clean'],
 [[title,*[val(data[k]['Elate']['cost'][m]) for m in ['Bridge','Copy','RandomCode','Broken','Raw','Direct','Idle','Clean']]]
   for k,title in names.items()])
effects=table(['Start','Late C','Late E','All 64 targets'],[[c,*[ci(data[c+'Interaction'][p]) for p in ['Clate','Elate','probe']]] for c in CASES])
copied=table(['Process','Late C','Late E'],[[name,*[ci(data[k][p]['diff']['Copy-Bridge'],1,5) for p in ['Clate','Elate']]] for k,name in names.items()])
quality=table(['Process','Period','Fast MSE','Corrected MSE','Saved % [95% interval]','Wins'],
 [[title,p,f"{e['Fast'][0]:.5f}",f"{e['Corrected'][0]:.5f}",ci(e['savings'],100,2),f"{e['savings'][3]}/20"]
  for key,title in names.items() for p in ['life','Elate'] for e in [data[key][p]['fast']]])
costs=table(['Process','Period',*METHODS],[[title,p,*[val(data[key][p]['cost'][m]) for m in METHODS]]
     for key,title in names.items() for p in [*PHASES,'probe']])
forecasts=table(['Process','Period',*METHODS[:7]],[[title,p,*[val(data[key][p]['forecast'][m]) for m in METHODS[:7]]]
     for key,title in names.items() for p in PHASES])
records={c+r:{s:example(s,c,r) for s in SEEDS} for c in CASES for r in REGIMES}
render(BASE,plot(),dict(names=METHODS,records=records),alternative=plot(True),timeline=trace(),
       main=main,copied=copied,effects=effects,quality=quality,contrast=comp(['Clate','Elate','probe']),
       costs=costs,forecasts=forecasts)
