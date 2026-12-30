from score import *
from reports.notebook import render,table
r=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
records=json.loads((BASE/'examples.json').read_text())
def pct(x):return f'{100*x:.2f}%'
def ci(z):return f'{100*z[0]:+.2f} [{100*z[1]:+.2f}, {100*z[2]:+.2f}]'
def phase(case,c,p='changed'):return r[case][c]['phase'][p]
def plot(case):
    s=f'''<svg xmlns="http://www.w3.org/2000/svg" width="526" height="296" viewBox="0 0 526 296" role="img">
<title>{case} forecasts by new receivers during remapping</title><rect width="526" height="296" rx="8" fill="#eef3ef"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#122e38">
<text x="16" y="29" font-size="21" font-weight="bold">{case} · fresh receivers</text><text x="16" y="54">Squared error saved over private prediction</text>'''
    for j in range(6):
        x=100+70*j
        s+=f'<path d="M{x} 73V257" stroke="#bfceca"/><text x="{x}" y="279" text-anchor="middle">{j*5}%</text>'
    for i,k in enumerate([0,1,3,4,2]):
        v,l,h=phase(case,'new')['summary'][k][:3]
        y=90+37*i
        color={2:'#006e6a',3:'#b84425'}.get(k,'#738690')
        s+=f'<text x="15" y="{y+5}">{METHODS["new"][k]}</text><rect x="100" y="{y-9}" width="{1400*v}" height="18" fill="{color}"/><path d="M{100+1400*l} {y}H{100+1400*h}m0 -5v10M{100+1400*l} {y-5}v10" stroke="#122e38" stroke-width="2"/><text x="506" y="{y+5}" text-anchor="end">{pct(v)}</text>'
    return s+'</g></svg>'

def trace(case):
    s=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 264" role="img"><title>{case} block savings of original receivers</title>
<g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#122e38"><text x="8" y="21" font-weight="bold">{case} · original receivers</text><rect x="568" y="34" width="168" height="191" fill="#f4e5db"/><text x="652" y="21" text-anchor="middle">Remapped</text>'''
    for j in range(0,161,32):
        s+=f'<text x="{64+j*5.25}" y="246" text-anchor="middle">{j}</text>'
    for j in [-.8,-.4,0,.4]:
        y=105-145*j
        col='#829c9e' if not j else '#c9d5d5'
        s+=f'<text x="54" text-anchor="end" y="{y+5}">{j:.0%}</text><path d="M64 {y}H904" stroke="{col}"/>'
    for k,col in [(-1,'#122e38'),(4,'#4d5ca6'),(0,'#738690'),(2,'#006e6a'),(1,'#b84425')]:
        x,ys=(0,r[case]['practice']) if k<0 else (96,r[case]['old']['curves'][k])
        pts=' '.join(f'{64+(x+i+.5)*5.25:.2f},{105-145*y:.2f}' for i,y in enumerate(ys))
        s+=f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>'
    return s+'</g></svg>'

def contrasts(c):
    return table(['World','Difference','Mean and interval','Positive','Median','Worst','Seed'],
        [[case,f'{METHODS[c][i]} − {METHODS[c][j]}',ci(z),f'{z[3]}/20',f'{100*z[4]:+.2f}',f'{100*z[5]:+.2f}',z[6]]
        for case in CASES for (i,j),z in zip(PAIRS[c],phase(case,c)['differences'])])

def phases(c):
    return table(['World','Phase','Blocks',*METHODS[c]],
        [[case,key,f'{b}–{e-1}',*[pct(x[0]) for x in phase(case,c,key)['summary']]]
        for case in CASES for key,(b,e) in PHASES.items()])

contacts=table(['World','Receiver','Method','Same ring','Adjacent site','Realized gain'],
    [[case,c,m,pct(d['same'][i][0]),pct(d['near'][i][0]),f"{d['gain'][i][0]:+.6f}"]
    for case in CASES for c in METHODS for d in [phase(case,c)] for i,m in enumerate(METHODS[c])])
diagnosis=table(['World','First offer','Trials','Predicted gain','Realized gain'],
    [[case,label,int(diag[case]['counts'][j]),*[f'{x:+.6f}' for x in diag[case]['means'][j]]]
    for case in CASES for j,label in enumerate(['Strongest','Weakest'])])
period=table(['World','Period','Difference','Mean and interval'],
    [[case,p,f'{METHODS[c][i]} − {METHODS[c][j]}',ci(phase(case,c,p)['differences'][k])]
    for case in CASES for c,p,k in [('new','early',2),('old','final',0)] for i,j in [PAIRS[c][k]]])
render(BASE,plot('Springs'),dict(records=records,names=METHODS),second=plot('Traffic'),
       springs=trace('Springs'),traffic=trace('Traffic'),old=contrasts('old'),new=contrasts('new'),
       oldph=phases('old'),newph=phases('new'),contacts=contacts,diagnosis=diagnosis,period=period)
