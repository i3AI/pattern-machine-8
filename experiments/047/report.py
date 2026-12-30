from score import *
from reports.notebook import render,table
data=json.loads((BASE/'summary.json').read_text())
diagnosis={c:json.loads((BASE/(c+'.json')).read_text())['mean'] for c in CASES}
def phase(c,r,p='mixed',split='all'):return data[c][r][split]['phase'][p]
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
def plot(mode):
    s=svg(535,323,mode+' readers · percent saved vs raw')+label(15,29,mode+' readers · error saved during mixing',size=20)
    x=lambda v:185+610*v
    for a in [-10,0,10,20,30,40]:
        s+=line(f'M{x(a/100)} 57V296','#93a6a0' if not a else '#cad9d3')+label(x(a/100),314,str(a)+'%','middle',13)
    for j,c in enumerate(CASES):
        s+=label(14,56+122*j,c)
        for u,k in enumerate([1,5,6,7]):
            v,l,h=phase(c,mode)['summary'][k][:3]
            y=75+j*122+u*25
            col=[ink,teal,red,'#7b9097'][u]
            s+=label(14,y+5,METHODS[k])+line(f'M185 {y}H{x(v)}',col,13)
            s+=line(f'M{x(l)} {y}H{x(h)}m0 -4v8M{x(l)} {y-4}v8',ink,1.5)+label(526,y+5,f'{v:+.1%}','end')
    return s+'</g></svg>'

def trace():
    s=svg(960,305,'Shared during and after mixing')
    for t,c in enumerate(CASES):
        left=60+471*t
        s+=label(left,26,c,size=20)+label(left+217,26,'Normal readings return')
        s+=f'<rect x="{left}" y="41" width="200" height="227" fill="#f6e4d9"/>'
        for v in [-.6,-.4,-.2,0,.2,.4]:
            y=129-v*195
            s+=label(left-6,y+5,f'{v:.0%}','end',13)+line(f'M{left} {y}h400','#899b94' if v==0 else '#cbd6d0')
        for j in range(0,33,8):s+=label(left+j*12.5,290,str(96+j),'middle')
        for r,col in [('Frozen',teal),('Live',red)]:
            for k in (2,5):
                ys=data[c][r]['all']['curve'][k][-32:]
                points=' '.join(f'{left+(j+.5)*12.5},{129-195*y}' for j,y in enumerate(ys))
                s+=f'<polyline fill="none" stroke="{col}" stroke-width="2.3" stroke-dasharray="{"4 4" if k==2 else "none"}" points="{points}"/>'
    return s+'</g></svg>'

def primary(mode):
    return table(['World','Comparison','Points and 95% interval','Positive','Median','Worst','Seed'],
        [[c,METHODS[k]+' − '+METHODS[j],ci(z),f'{z[3]}/20',f'{100*z[4]:+.2f}',f'{100*z[5]:+.2f}',z[6]]
         for c in CASES for (k,j),z in zip(PAIRS,phase(c,mode)['diff'])])
width=table(['World','Readers','Early gap','Late gap','Late minus early'],
    [[c,r,*[ci(phase(c,r,p)['diff'][-1]) for p in ['early','late']],ci(data[c][r]['all']['gapChange'])]
     for c in CASES for r in MODES])
def periods(c):
    return table(['Readers','Channels','Period',*METHODS],
        [[r,f,p,*[pct(z[0]) for z in d['summary']]] for r in MODES for f in SPLITS
         for p,d in data[c][r][f]['phase'].items()])
def matches(mode):
    return table(['World','Method','True pair offered','True pair used','Wrong pairing','Untouched saved','Restored saved'],
      [[c,m,*[f"{np.mean(data[c][mode][key][k-1][-32:-16]):.1%}" for key in ['offers','true','false']],
        pct(phase(c,mode,'mixed','untouched')['summary'][k][0]),pct(phase(c,mode,'restored')['summary'][k][0])]
       for c in CASES for k,m in enumerate(METHODS) if k])
bias=table(['World','Readers','Method','Mean error component','Fluctuations','Total saved'],
    [[c,r,METHODS[k],*[f'{100*z:+.2f}' for z in diagnosis[c][j][k]],pct(phase(c,r)['summary'][k][0])]
      for c in CASES for j,r in enumerate(MODES) for k in [1,5,6,7]])
render(BASE,plot('Frozen'),dict(names=METHODS,records=json.loads((BASE/'examples.json').read_text())),
       live=plot('Live'),trace=trace(),pf=primary('Frozen'),pl=primary('Live'),width=width,
       springs=periods('Springs'),traffic=periods('Traffic'),mf=matches('Frozen'),ml=matches('Live'),bias=bias)
