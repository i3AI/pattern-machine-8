import json
from run import *
from reports.notebook import table,render
r=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
def pct(x):return f'{x:.1%}'
def ci(s):return f'{100*s[0]:.2f} [{100*s[1]:.2f}, {100*s[2]:.2f}]'
def stat(c,a,k,p='stable',m=0):
    return r[c]['phase'][p][str(a)]['summary'][k][m]
def plot(case):
    s=f'''<svg xmlns="http://www.w3.org/2000/svg" width="525" height="338" viewBox="0 0 525 338" role="img">
<title>{case} before the change and late in the changed regime</title><rect width="525" height="338" fill="#eef3ef" rx="8"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#122e38">
<text x="16" y="30" font-size="21" font-weight="bold">{case} · 11 versus 132 candidates</text><text x="16" y="55">Squared error saved over private prediction</text>'''
    for i in range(5):
        x=133+86*i
        s+=f'<path d="M{x} 75V254" stroke="#c3d4d0"/><text x="{x}" y="276" text-anchor="middle">{i*20}%</text>'
    for j,(a,label,p) in enumerate([(32,'Short · stable','stable'),(384,'Long · stable','stable'),(384,'Long · shifted','late')]):
        y=83+60*j
        s+=f'<text x="14" y="{y+23}">{label}</text>'
        for b,k in enumerate((0,2)):
            c=['#006e6a','#b84425'][b]
            v,l,h=stat(case,a,k,p)[:3]
            z=y+b*20
            s+=f'<rect x="133" y="{z}" width="{430*v}" height="14" fill="{c}"/><path d="M{133+l*430} {z+7}H{133+h*430}m0 -4v8M{133+l*430} {z+3}v8" stroke="#122e38" stroke-width="1.7"/><text x="{142+h*430}" y="{z+13}">{v:.1%}</text>'
    return s+'''<rect x="59" y="303" width="20" height="12" fill="#006e6a"/><text x="88" y="315">Base 11</text><rect x="237" y="303" width="20" height="12" fill="#b84425"/><text x="267" y="315">Independent 132</text></g></svg>'''

def movement():
    s='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 930 310" role="img" aria-label="Fraction of both physical neighbors heard over 64 scored blocks"><g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="15">'''
    for j,c in enumerate(CASES):
        x=59+457*j
        s+=f'<text x="{x}" y="25" font-weight="bold" font-size="19">{c}</text><rect x="{x+96}" y="48" width="192" height="176" fill="#f4e9e1"/>'
        for y in range(3):
            h=224-y*88
            s+=f'<path d="M{x} {h}h384" stroke="#b8c6c3"/><text x="{x-8}" y="{h+5}" text-anchor="end">{50*y}%</text>'
        for t in (0,16,32,48,64):
            s+=f'<text x="{x+t*6}" y="246" text-anchor="middle">{t}</text>'
        for k,col in zip([0,2,4],['#006e6a','#b84425','#405a89']):
            line=' '.join(f'{x+3+6*t},{224-176*v:.2f}' for t,v in enumerate(r[c]['curves']['384'][k]['coverage'][-64:]))
            s+=f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{line}"/>'
    for j,(label,col) in enumerate(zip(['Base 11','Independent 132','Views 132'],['#006e6a','#b84425','#405a89'])):
        x=150+232*j
        s+=f'<path d="M{x} 282h30" stroke="{col}" stroke-width="4"/><text x="{x+39}" y="287">{label}</text>'
    return s+'</g></svg>'

setup=table(['Candidate pool','Springs short','Springs long','Traffic short','Traffic long'],
       [[label,*[ci(stat(c,a,k)) for c in CASES for a in AGES]] for k,label in enumerate(KINDS)])
interactions=[]
for c in CASES:
    for j in (2,4):
        d=r[c]['diffs']['stable'][str(j)]
        v=d['interaction']
        interactions.append([c,KINDS[j],ci(v),f'{v[3]}/20',pct(v[4]),pct(v[5])+' ('+str(v[6])+')',ci(d['penalty'][1])])
interaction=table(['Domain','Pool','Extra benefit of practice','Positive','Median','Worst (seed)','Long deficit vs 11'],interactions)
methods=table(['Domain','Pool','Rank','First','Sum','Old','Rank over First · points','Change vs 11 · points'],
    [[c,KINDS[k],*[pct(stat(c,384,k,'stable',m)[0]) for m in range(4)],ci(r[c]['phase']['stable']['384']['advantage'][k]),
      ci(r[c]['diffs']['stable'][str(k)]['relative'][1]) if k else 'Reference'] for c in CASES for k in range(6)])
phases=table(['Domain','Pool','Full test','Switch','Late change','Restoration','Final','Final Old','Final gap vs 11'],
    [[c,KINDS[k],*[pct(stat(c,384,k,p)[0]) for p in ['whole','change','late','return','final']],
      pct(stat(c,384,k,'final',3)[0]),ci(r[c]['diffs']['final'][str(k)]['penalty'][1]) if k else 'Reference']
      for c in CASES for k in range(6)])
exposure=[]
for c in CASES:
    for k in [0,2,4]:
        for label in ['stable','late','final']:
            p=r[c]['phase'][label]['384']
            exposure.append([c,KINDS[k],label,pct(p['coverage'][k][0]),pct(p['focal'][k][0]),*[f'{x:.1f}' for x in p['visits'][k]]])
access=table(['Domain','Pool','Period','Neighbors heard','Focal share','First visits','Second visits','Explorer visits'],exposure)
curves={}
for c in CASES:
    curves[c]=[]
    for age in AGES:
        row=[]
        for k in range(6):
            v=r[c]['curves'][str(age)][k]
            # Equal-weight block summaries for the interactive trace only.
            row.append({q:v[q] for q in ('savings','coverage')})
        curves[c].append(row)
payload=dict(names=METHODS,kinds=KINDS,records=json.loads((BASE/'examples.json').read_text()),curves=curves)
render(BASE,plot(CASES[0]),payload,second=plot(CASES[1]),movement=movement(),setup=setup,interaction=interaction,methods=methods,phases=phases,access=access)
