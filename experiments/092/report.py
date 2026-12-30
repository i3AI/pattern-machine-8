from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
short=['S → Q · 3','Q → S · 3','S → Q · 12','Q → S · 12']
ink='#122e38';teal='#006e6a';rust='#b84425'
def chart(scene):
    rows=[v[scene]['cost']['Late'] for v in Z.values()]
    names=['Private','Idle']
    title={'Local':'Only the helper changes','Together':'All actors change together','Stagger':'Actors change in thirds'}[scene]
    extent=max(max(abs(e) for e in r['Return_'+name][1:3]) for r in rows for name in names)
    step=np.ceil(extent/.02)/100
    out=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 526 317" width="526" height="317" role="img"><title>{title}</title><rect width="526" height="317" rx="8" fill="#edf2ee"/><g fill="{ink}" font-size="15" font-family="Arial,sans-serif">'
    def line(x,y,u,v,c='#c7d8d4',w=1):return f'<path d="M{x} {y}L{u} {v}" stroke="{c}" stroke-width="{w}"/>'
    def txt(x,y,t,size=15,anchor='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
    out+=txt(17,31,title,21)
    scale=lambda v:300+94*v/step
    for t in [-2,-1,0,1,2]:
        x=scale(t*step);out+=line(x,78,x,277,ink if t==0 else '#c7d8d4')+txt(x,299,f'{t*step:.2f}',14,'middle')
    for j,c in enumerate([teal,rust]):
        x=21+j*235;out+=line(x,56,x+24,56,c,4)+txt(x+34,62,'Saving vs '+names[j])
        for h,(label,row) in enumerate(zip(short,rows)):
            y=105+h*47
            if not j:out+=txt(14,y+5,label)
            a=row['Return_'+names[j]]
            p,lo,hi=map(scale,a[:3]);y+=16*j-8
            assert 100<lo<hi<515
            out+=line(lo,y,hi,y,c,2)+f'<circle cx="{p}" cy="{y}" r="5" fill="{c}"/>'
    return out+'</g></svg>'
def ci(v):return f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]'
def tab(rows,lab='Comparison'):return table([lab,*short],rows)
def terms(spec):
    return tab([[label,*[ci(v[s][metric][w][key]) for v in Z.values()]] for label,s,metric,w,key in spec])
def late(metric):
    return terms([(k.replace('_',' vs '),'Together',metric,'Late',k) for k in Z[LABELS[0]]['Together'][metric]['Late'] if '_' in k])
def describe(z):
    global Z
    Z=z
    when=terms([(s+' · '+w,s,'cost',w,'Return_Idle') for s in SCENES for w in ['All','Changed','Early','Late']])
    guard=terms([(s+' · '+w,s,'cost',w,'Return_Private') for s in SCENES for w in ['Changed','Late']])
    helper=terms([(s+' · '+h+' vs '+b,s,m,'Late',h+'_'+b) for s in SCENES for m,b in [('helperCost','Idle'),('totalLoss','Zero')] for h in ['Effect','Sense']])
    absolute=tab([[s+' · '+n,*[f'{v[s]["cost"]["Late"]["mean"][i]:.5f}' for v in Z.values()]] for s in SCENES for i,n in enumerate(NAMES)],'Late cost')
    before=tab([[s,*[f'{v[s]["cost"]["Before"]["mean"][0]:.5f}' for v in Z.values()]] for s in SCENES],'Before · all methods')
    wins=tab([[s+' · '+key+' · '+metric,*[f'{v[s]["cost"]["Late"]["Return_"+key][i]:.4f}' if i in (4,5) else v[s]['cost']['Late']['Return_'+key][i] for v in Z.values()]] for s in SCENES for key in ['Private','Idle'] for i,metric in [(3,'wins / 16'),(4,'median'),(5,'worst'),(6,'worst seed')]],'Late saving over')
    cum=tab([[s+' · '+str(2944+i*128),*[f'{v[s]["cumulative"][i]:+.4f}' for v in Z.values()]] for s in SCENES for i in range(10)],'Exclusive endpoint')
    return dict(when=when,guard=guard,helper=helper,absolute=absolute,before=before,wins=wins,cum=cum,
           late=late('cost'),effect=late('effect'),joint=chart('Together'),local=chart('Local'),stagger=chart('Stagger'))
import run
primary=Z
repeat=json.loads((HERE/'repeat'/'summary.json').read_text())
start=json.loads((HERE/'startup.json').read_text())
rates=tab([[label+' · '+time,*[f"{start[str(k)]['rate'][d][t][0]:.1%}" for k in range(0,12,3)]]
    for d,label in enumerate(['Original','Repeat']) for t,time in enumerate(['0–31','32–63','64–95','96–4,095','Last 640'])],'Helper · commands used')
startup=tab([[h,*[ci(start[str(k)]['extra'][j]) for k in range(0,12,3)]] for j,h in enumerate(['Effect','Sense'])],'Additional cost')
samples={};brief={}
for k in range(24):
    run.BASE=HERE if k<12 else HERE/'repeat'
    a=group(k%12);q=(primary if k<12 else repeat)[LABELS[(k%12)//3]][SCENES[k%3]]
    samples[str(k)]=[{m:x[h].tolist() for m,x in a.items() if m not in ('cost','effect','helperCost','totalLoss','zero')} for h in range(16)]
    brief[str(k)]=dict(curves={f:q[f]['line'] for f in ['cost','effect','helperCost']},raw=q['cost']['Late']['raw'])
params=describe(primary)
params.update({'r'+k:v for k,v in describe(repeat).items()})
render(HERE,params['joint'],dict(names=NAMES,samples=samples,brief=brief),rates=rates,startup=startup,**params)
