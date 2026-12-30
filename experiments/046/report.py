from score import *
from reports.notebook import table,render
results=json.loads((BASE/'summary.json').read_text())
records=json.loads((BASE/'examples.json').read_text())
def phase(case,c='Mix',p='early',split='all'):return results[case][c][split]['phase'][p]
def pct(x):return f'{100*x:.1f}%'
def ci(z):return f'{100*z[0]:+.2f} [{100*z[1]:+.2f}, {100*z[2]:+.2f}]'
def plot(case):
    s=f'''<svg xmlns="http://www.w3.org/2000/svg" width="534" height="290" viewBox="0 0 534 290" role="img">
<title>{case} · savings in the first four blocks after mixing</title><rect width="534" height="290" rx="8" fill="#edf3ef"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#122e38">
<text x="15" y="30" font-size="21" font-weight="bold">{case} · after mixing</text><text x="15" y="55">Error saved over continued learning on raw inputs</text>'''
    x=lambda v:116+550*v
    for j in range(0,61,10):
        a=x(j/100)
        s+=f'<path d="M{a} 73V249" stroke="#c5d6d0"/><text x="{a}" y="271" text-anchor="middle">{j}%</text>'
    for j,k in enumerate([2,3,5,4,6]):
        v,l,h=phase(case)['summary'][k][:3]
        y=91+35*j
        color={2:'#b84425',4:'#006e6a'}.get(k,'#7b9097')
        s+=f'<text x="15" y="{y+5}">{METHODS[k]}</text><rect x="116" y="{y-8}" width="{550*v}" height="16" fill="{color}"/><path d="M{x(l)} {y}H{x(h)}m0 -5v10M{x(l)} {y-5}v10" stroke="#122e38" stroke-width="2"/><text x="519" y="{y+5}" text-anchor="end">{v:.1%}</text>'
    return s+'</g></svg>'


def trajectory(case):
    s=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 283" role="img"><title>{case} · repair during mixing and restoration</title>
<g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#122e38"><text x="12" y="22" font-weight="bold">{case} · sensors mixed</text><text x="680" y="22" text-anchor="middle">Original readings restored</text><rect x="69" width="416" y="34" height="211" fill="#f5e7de"/>'''
    for j in range(0,33,4):
        s+=f'<text x="{69+26*j}" y="267" text-anchor="middle">{96+j}</text>'
    for z in [-1.5,-1,-.5,0,.5]:
        y=104-86*z
        col='#829992' if not z else '#c5d6d0'
        s+=f'<text x="60" y="{y+5}" text-anchor="end">{z:.0%}</text><path d="M69 {y}H901" stroke="{col}"/>'
    r=results[case]['Mix']['all']
    for ys,col in [(r['repairCurve'],'#b84425'),(r['curve'][4],'#006e6a')]:
        pts=' '.join(f'{82+26*i},{104-86*y:.2f}' for i,y in enumerate(ys))
        s+=f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.7"/>'
    return s+'</g></svg>'


def primary():
    rows=[]
    for case in CASES:
        d=phase(case)
        for k in [0,3,5,2,1,9,6,-1]:
            z=d['diff'][k] if k>=0 else d['repair']
            rows.append([case,'Shared − '+METHODS[k] if k>=0 else 'Repair vs Locked',ci(z),f'{z[3]}/20',
                      f'{100*z[4]:+.2f}',f'{100*z[5]:+.2f}',z[6]])
    return table(['World','Comparison','Mean and interval','Positive','Median','Worst','Seed'],rows)


def periods(case):
    return table(['Change','Period',*METHODS,'Repair vs Locked'],
        [[c,p,*[pct(z[0]) for z in d['summary']],pct(d['repair'][0])]
         for c in CONDITIONS for p in PHASES for d in [phase(case,c,p)]])


def diagnostics(case):
    return table(['Change','Subset','Period','Shared saving','Repair vs Locked','Raw distance','Shared distance','Repair distance','Shared updates','Repair updates'],
        [[c,split,p,pct(d['summary'][4][0]),pct(d['repair'][0]),f"{d['raw']:.3f}",*[f"{d['distance'][k]:.3f}" for k in (2,4)],*[pct(d['acceptance'][k]) for k in (2,4)]]
         for c in CONDITIONS for split in SPLITS[1:] for p in PHASES if p not in ('prefix','suffix') for d in [phase(case,c,p,split)]])

early=table(['World','Change','Shared vs Direct','Shared − Sign','Repair vs Locked'],
    [[case,c,ci(d['summary'][4]),ci(d['diff'][2]),ci(d['repair'])]
     for case in CASES for c in CONDITIONS for d in [phase(case,c)]])
when=table(['World','Comparison','First 29','Next 92','First four','Later 12','Return block','Late return','Overall'],
    [[case,label,*[pct((phase(case,'Mix',p)['repair'] if j else phase(case,'Mix',p)['summary'][4])[0])
    for p in ['prefix','suffix','early','late','return','final','whole']]]
    for case in CASES for j,label in enumerate(['Shared vs Direct','Repair vs Locked'])])
render(BASE,plot('Springs'),dict(records=records,names=METHODS),second=plot('Traffic'),springs=trajectory('Springs'),traffic=trajectory('Traffic'),primary=primary(),early=early,when=when,sp=periods('Springs'),tr=periods('Traffic'),ds=diagnostics('Springs'),dt=diagnostics('Traffic'))
