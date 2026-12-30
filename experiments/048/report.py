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
    s=svg(534,266,c+' · Across vs Fast')+label(15,31,c+' · error saved by the other world',size=20)
    x=lambda z:320+3000*z
    for v in [-6,-4,-2,0,2,4]:
        s+=line(f'M{x(v/100)} 61V220','#8a9e99' if not v else '#cbd6d0')+label(x(v/100),244,str(v)+'%','middle')
    for i,(metric,title) in enumerate([('centered','Fluctuations'),('total','Total'),('first','First 8'),('rest','Last 49')]):
        v,l,h=data[c]['late'][metric]['summary']['Across'][:3]
        y=78+41*i
        s+=label(14,y+5,title)+line(f'M320 {y}H{x(v)}',teal if v>0 else red,18)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -6v12M{x(l)} {y-6}v12',ink,1.6)+label(523,y+5,f'{v:+.2%}','end')
    return s+'</g></svg>'

def trace():
    s=svg(962,311,'Centered error saved in successive groups of sixteen blocks')
    for i,c in enumerate(CASES):
        left=49+i*478
        s+=label(left,29,c,size=20)+f'<rect x="{left+272}" width="136" y="43" height="222" fill="#dce8e1"/>'
        for k in [-2,0,2,4,6,8]:
            y=205-19*k
            s+=line(f'M{left} {y}h408','#9aada4' if not k else '#cad9d3')+label(left-6,y+5,str(k)+'%','end',13)
        for k in [0,64,128,192,256,320,384]:s+=label(left+17*k/16,288,str(k),'middle',14)
        for k,color in [(4,'#617c97'),(5,teal),(7,red),(9,ink)]:
            pts=' '.join(f'{left+8.5+j*17},{205-v*1900}' for j,v in enumerate(data[c]['curve'][k]))
            s+=f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.6"/>'
    return s+'</g></svg>'

def results(c):
    return table(['Method','Fluctuations [95% interval]','Total [95% interval]','Offset contribution','First 8','Last 49'],
        [[k,*[ci(data[c]['late'][m]['summary'][k]) for m in ['centered','total']],
          *[f"{100*data[c]['late'][m]['summary'][k][0]:+.2f}" for m in ['offset','first','rest']]] for k in METHODS])

def periods(c):
    return table(['Period','Measure',*METHODS],
       [[p,metric,*[f'{v[0]:+.2%}' for v in data[c][p][metric]['summary'].values()],*(['—'] if b<128 else [])]
        for p,(b,e) in PHASES.items() for metric in ['centered','total','first','rest','offset']])
def compare(c):
    return table(['Contrast','Points [95% interval]','Positive','Median','Worst','Seed'],
       [[p,ci(z),f'{z[3]}/20',f'{100*z[4]:+.2f}',f'{100*z[5]:+.2f}',z[6]]
        for p,z in data[c]['late']['centered']['diff'].items()])
def width(c):
    return [c,*[ci(data[c][p]['centered']['diff']['Across-One']) for p in ['developing','late']],ci(data[c]['change'])]
sizes=table(['Receiver','12 vs 1 · blocks 64–127','12 vs 1 · blocks 256–383','Change in advantage'],[width(c) for c in CASES])
extra=json.loads((BASE/'diagnostic.json').read_text())
offset=table(['Receiver','Bias','Alignment','Squared shift','Offset total','Fluctuations¹','Total'],
    [[c,*[f'{100*v:+.3f}' for v in a],f'{100*sum(a):+.3f}',f"{100*(data[c]['late']['total']['summary']['Across'][0]-sum(a)):+.3f}",
      f"{100*data[c]['late']['total']['summary']['Across'][0]:+.3f}"] for c,a in zip(CASES,extra['mean'])])
render(BASE,plot('Springs'),dict(names=METHODS,records=json.loads((BASE/'examples.json').read_text())),other=plot('Traffic'),trace=trace(),
       s=results('Springs'),t=results('Traffic'),sp=periods('Springs'),tp=periods('Traffic'),sc=compare('Springs'),tc=compare('Traffic'),sizes=sizes,offset=offset)
