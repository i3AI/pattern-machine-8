from score import *
from reports.notebook import render,table
data=json.loads((BASE/'summary.json').read_text())
def pct(v):return f'{100*v:+.2f}%'
def ci(v):return f'{v[0]*100:+.2f} [{v[1]*100:+.2f}, {v[2]*100:+.2f}]'
teal='#006e6a'
red='#b84425'
ink='#122e38'
def svg(w,h,title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{title}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{ink}">'
def label(x,y,t,anchor='start',size=15):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,color,width=1):
    return f'<path d="{path}" stroke="{color}" fill="none" stroke-width="{width}"/>'
def plot(c):
    s=svg(540,306,c+' · lifetime, 36 sensors')
    s+=label(15,31,c+' · 36 sensors',size=21)
    x=lambda v:170+8800*v
    for v in [0,1,2,3]:
        s+=line(f'M{x(v/100)} 50V274','#829989' if v==0 else '#cad9d3')+label(x(v/100),294,str(v)+'%','middle',14)
    for j,k in enumerate(['Late','Forward','Self','Fixed','Repeat','Regular']):
        v,l,h=data[c+'36']['life']['summary'][k][:3]
        y=65+38*j
        color='#557790' if k=='Regular' else (teal if k=='Repeat' else red if v<0 else '#869d94')
        s+=label(13,y+5,k)+line(f'M{x(0)} {y}H{x(v)}',color,19)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -6v12M{x(l)} {y-6}v12',ink,1.6)+label(531,y+5,f'{v:+.2%}','end')
    return s+'</g></svg>'


def trace():
    s=svg(960,321,'Total error saved by time with 36 sensors')
    for j,c in enumerate(CASES):
        l=54+j*475
        s+=label(l,29,c,size=20)+label(l+177,29,'Faster')
        s+=f'<rect x="{l+136}" width="136" y="44" height="227" fill="#f8dbc8"/>'
        for v in [-1,0,1,2,3,4]:
            y=211-38*v
            s+=line(f'M{l} {y}h408','#879c94' if not v else '#c2d4ca')+label(l-4,y+5,str(v)+'%','end',13)
        for k in [0,3072,6144,9216]:s+=label(l+408*k/T,297,str(k),'middle')
        for k,color in [(3,red),(2,teal),(7,'#557790')]:
            values=data[c+'36']['curve'][k]
            points=' '.join(f'{l+(t+.5)*408/36:.2f},{211-3800*v:.2f}' for t,v in enumerate(values))
            dash='5 3' if k==7 else 'none'
            s+=f'<polyline points="{points}" stroke-width="2.6" fill="none" stroke="{color}" stroke-dasharray="{dash}"/>'
    return s+'</g></svg>'


def contrast():
    return table(['World','Difference','Points [95% interval]','Positive','Median','Worst','Seed'],
        [[c,key,ci(v),f'{v[3]}/20',f'{100*v[4]:+.2f}',f'{100*v[5]:+.2f}',v[6]]
         for c,d in data.items() for key,v in d['life']['diff'].items()])
periods=table(['World','Period',*METHODS],[[k,p,*[pct(v[0]) for v in d[p]['summary'].values()]] for k,d in data.items() for p in PHASES])
contacts=table(['World','Packets per sensor','Chance','Fast','Repeat','Regular','Fixed'],
    [[c+str(n),f"{np.mean(np.array(data[c+str(n)]['counts'])[:,0]):.1f}",f'{3/(n-1):.1%}',*[f'{v[0]:.1%}' for v in data[c+str(n)]['contacts']]] for c in CASES for n in SIZES])
primary=table(['World','Repeat vs Fast','Over Self','Over Fixed','Over Forward','Over Regular'],
    [[k,*[ci(d['life']['diff']['Repeat-'+m]) for m in ['Fast','Self','Fixed','Forward','Regular']]] for k,d in data.items()])
details=table(['World','Repeat','Regular','Long','Direct','Repeat vs signal¹','Regular vs signal¹'],
    [[k,*[pct(d[p]['summary'][m][0]) for p,models in [('life',['Repeat','Regular','Long','Direct']),('signal',['Repeat','Regular'])] for m in models]] for k,d in data.items()])
records={s:json.loads((BASE/'examples'/f'{s}.json').read_text()) for s in SEEDS}
render(BASE,plot('Bursts'),dict(names=METHODS,records=records),other=plot('Motion'),trace=trace(),primary=primary,
       contacts=contacts,details=details,contrasts=contrast(),periods=periods)
