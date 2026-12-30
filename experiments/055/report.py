from score import *
from reports.notebook import render,table

data=json.loads((BASE/'summary.json').read_text())
teal='#006e6a'
red='#b84425'
blue='#56758b'
ink='#122e38'
names={c+r:f'{c} · {r.lower()}' for c in CASES for r in REGIMES}
def svg(w,h,title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{title}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{ink}">'
def label(x,y,t,anchor='start',size=15):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,color,width=1):
    return f'<path d="{path}" stroke="{color}" fill="none" stroke-width="{width}"/>'
def plot(c):
    title=c+' · cost while the outcome is hidden'
    s=svg(540,309,title)+label(16,30,title,size=19)
    x=lambda v:112+(v-.3)*660
    for v in [.3,.4,.5,.6,.7,.8]:
        s+=line(f'M{x(v)} 49V274','#cad9d3')+label(x(v),296,str(v),'middle',14)
    for j,k in enumerate(['Idle','Direct','Open','Relay','Factored']):
        y=72+45*j
        s+=label(12,y+5,k)
        for i,r in enumerate(REGIMES):
            a,b,h=data[c+r]['hidden']['cost'][k][:3]
            dy=y-8+16*i
            color='#526d61' if i==0 else (red if k=='Direct' else teal)
            s+=line(f'M{x(b)} {dy}H{x(h)}',color,2)
            s+=f'<circle cx="{x(a)}" cy="{dy}" r="5" fill="{color}"/>'
            s+=f'<text x="525" y="{dy+5}" text-anchor="end" fill="{color}">{a:.4f}</text>'
    return s+'</g></svg>'


def trace():
    s=svg(992,460,'Outcome cost in 128-decision windows')
    for i,(key,title) in enumerate(names.items()):
        x=46+i%2*490
        y=193+i//2*226
        s+=label(x,y-163,title,size=19)
        s+=f'<rect x="{x+168}" y="{y-151}" width="189" height="151" fill="#f6e5d7"/><rect x="{x+336}" y="{y-151}" width="21" height="151" fill="#edc7ad"/>'
        for v in [.3,.5,.7]:
            pos=y-300*(v-.3)
            s+=line(f'M{x} {pos}h420','#bacac3')+label(x-6,pos+5,v,'end',13)
        for k in [0,G,J,D]:s+=label(x+420*k/D,y+20,k,'middle',13)
        for k,color in [(4,red),(5,blue),(1,'#947426'),(0,teal)]:
            pts=' '.join(f'{x+(t+.5)*10.5},{y-300*(z-.3):.2f}' for t,z in enumerate(data[key]['curve'][k]))
            s+=f'<polyline points="{pts}" stroke="{color}" stroke-width="2.4" fill="none" stroke-dasharray="{"4 3" if k==5 else "none"}"/>'
    return s+'</g></svg>'


def example(s,c,r):
    a=load(s,c,r)
    f=feedback(s,c,r)
    moments=[]
    for j,t in enumerate(TIMES):
        row=dict(time=t,goal=a['goal'][t]*.7,state=a['states'][j],fast=f['sample'][j],
                 tick=f['first'][j],mean=f['mean'][j],chosen=a['chosen'][t],explore=bool(a['explore'][t]))
        row.update({k:a[k][t//32] for k in ['lower','open','relay']})
        row.update({k:(a[k][t//32]!=0) for k in ['openJ','relayJ']})
        row.update({k:a[k][t] for k in ['act','pred','out','level','levelPred','local']})
        moments.append({k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in row.items()})
    return dict(H=a['H'].tolist(),moments=moments)


def ci(v,scale=1,digits=4):return f'{scale*v[0]:+.{digits}f} [{scale*v[1]:+.{digits}f}, {scale*v[2]:+.{digits}f}]'
def mean(v):return f'{v[0]:.4f}'
def pct(v):return f'{v[0]:.1%}'
def comp(periods,local=False):
    cols=['Setting','Period','Difference','Mean [95% interval]','Wins','Median','Worst','Seed']
    return table(cols,[[title,p,k.replace('-',' − '),ci(v),f'{v[3]}/20',f'{v[4]:+.4f}',f'{v[5]:+.4f}',v[6]]
      for key,title in names.items() for p in periods for k,v in data[key][p]['localDiff' if local else 'costDiff'].items()])


main=table(['World','Period','Stable','Changed','Increase [95% interval]'],
 [[c,p,*[mean(data[c+r][k]['costDiff']['Direct-Open']) for r in REGIMES],ci(data[c+'Interaction'][k])]
  for c in CASES for k,p in [('probe','First probes'),('hidden','Hidden requests')]])
links=table(['Setting','Old wiring','New wiring','At first goal','Open finds','Relay finds','Motor slots','Active motor slots'],
 [[title,*[pct(data[key]['extra'][k]) for k in ['lowerBefore','lowerNew','lower','upper','relay','shortcuts','activeShortcuts']]]
    for key,title in names.items()])
quality=table(['Setting','Fast MSE','Corrected MSE','Saved % [95% interval]'],
 [[title,f"{e['fast'][0]:.5f}",f"{e['corrected'][0]:.5f}",ci(e['feedback'],100,2)] for key,title in names.items() for e in [data[key]['extra']]])
costs=table(['Setting','Period',*METHODS],[[title,p,*[mean(data[key][p]['cost'][m]) for m in METHODS]]
     for key,title in names.items() for p in ['original','adapt','probe','first','early','later','hidden','reveal','late','back']])
forecasts=table(['Setting','Period',*METHODS[:6]],[[title,p,*[mean(data[key][p]['forecast'][m]) for m in METHODS[:6]]]
     for key,title in names.items() for p in ['hidden','reveal','late','life']])
levels=table(['Setting','Period',*LOCAL],[[title,p,*[mean(data[key][p]['local'][m]) for m in LOCAL]]
     for key,title in names.items() for p in ['original','adapt','probe','returnProbe','back']])
records={c+r:{s:example(s,c,r) for s in SEEDS} for c in CASES for r in REGIMES}
render(BASE,plot('Store'),dict(names=METHODS,local=LOCAL,records=records),
       alternative=plot('Queue'),timeline=trace(),main=main,links=links,quality=quality,
       contrast=comp(['probe','hidden']),periods=comp(['first','reveal','late']),
       single=comp(['probe','returnProbe'],True),costs=costs,forecasts=forecasts,levels=levels)
