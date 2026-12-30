from score import *
from reports.notebook import render,table
Z,D=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
labels=[('Tone' if d else 'Motion')+f' · {k}' for k,d in cases.values()]
ink='#122e38';teal='#006e6a';red='#b84425';blue='#596b97'
def line(x,y,b,c,w=1):
    return f'<path d="M{x} {y}H{b}" stroke="{c}" stroke-width="{w}"/>'
def label(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
def chart(signals=False):
    title='Predicted separation vs random' if signals else 'Utility gained over no movement'
    out=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 312" width="520" height="312" role="img"><title>{title}</title><rect width="520" height="312" rx="8" fill="#edf2ee"/><g font-family="Arial,sans-serif" fill="{ink}">'+label(18,30,title,21)
    for i,v in enumerate(['Coupled','Blocked'] if signals else ['Ordinary choices','All active choices']):
        x=21+i*225
        out+=line(x,57,x+24,[teal,red][i],4)+label(x+34,62,v)
    scale=lambda x:118+60*x if signals else 415+478*x
    for v in ([0,1,2,3,4,5,6] if signals else [-.6,-.4,-.2,0,.1]):
        x=scale(v);c=ink if v==0 else '#c9d8d4'
        out+=f'<path d="M{x} 79V269" stroke="{c}"/>'+label(x,291,v,14,'middle')
    for j,(lab,z) in enumerate(zip(labels,Z.values())):
        y=102+47*j
        out+=label(16,y+5,lab)
        for i,c in enumerate([teal,red]):
            row=z['Motor']['separation']['AskRandom'][i] if signals else z[['Ordinary','Active'][i]]['utility']['AskRest'][0]
            mid,lo,hi=map(scale,row[:3]);q=y-8+16*i
            out+=line(lo,q,hi,c,2)+f'<circle cx="{mid}" cy="{q}" r="5" fill="{c}"/>'
    return out+'</g></svg>'
def ci(s):return f'{s[0]:+.3f} [{s[1]:+.3f}, {s[2]:+.3f}]'
def comparisons(entries):
    return table(['Paired difference',*labels],[[name,*[ci(z[w][field][pair][b]) for z in Z.values()]] for name,w,field,pair,b in entries])
effects=comparisons([(w+' · '+p,w,'utility',p,0) for w in ['Active','Ordinary'] for p in ['AskRest','AskRandom','AskStrong','AskShift','InformedRest','GivenGreedy']]+[
    ('Level MSE saved · AskRandom','Ordinary','level','AskRandom',0),
    ('Separation · AskRandom','Motor','separation','AskRandom',0),
    ('Blocked separation · AskRandom','Motor','separation','AskRandom',1),
    ('Blocked ordinary · AskRandom','Ordinary','utility','AskRandom',1),
    ('Coupled less blocked · AskRandom','Ordinary','utility','AskRandom',2)])
timing=comparisons([(w,w,'utility','AskRest',0) for w in ['Start','Familiar','Novel','OrdNovel','Switch','EarlyB','LateB','Return','EarlyA','LateA','Probe']]+[(w+' · AskGreedy',w,'payoff','AskGreedy',0) for w in ['Release','EarlyRelease']])
timing+=table(['Ask · payoff',*labels],[[name,*[ci(z[w][field][0]) for z in Z.values()]] for w,field,name in [('Updated','mute','Visit memory'),('Release','uniform','Chosen port')]])
diag=table(['Coupled',*labels],[[name,*[ci(z['Coupled'][field]) for z in D.values()]] for name,field in [('Price · Ask','price'),('Price · Random','priceRandom'),('Free · Ask − Rest','freeRest'),('Free · Ask − Random','freeRandom'),('Cost disagreement · Ask − Random','difference'),('Challenger MSE − deployed','advantage'),('Ordinary cost MSE · Random − Ask','ordinary')]])
detail=''
for lab,(key,z) in zip(labels,Z.items()):
    for b,condition in enumerate(conditions):
        detail+=f'<details><summary>{lab} · {condition}</summary>'
        rows=[];counts=[];contrasts=[]
        for w,v in z.items():
            a=v['means']
            if w!='Motor':
                counts.append([w,sum(v['raw']['count']),f"{a['work']:.4f}",f"{a['energy']:.3f}"])
                for i,name in enumerate(NAMES):
                    rows.append([w+' · '+name,sum(np.array(v['raw']['mature'])[:,b,i]),*[f'{a[m][b][i]:.4f}' for m in ['utility','payoff','rest','error','regret','align','level','hit','port','forecast','changed']]])
            for field,items in v.items():
                if field in ('raw','means'):continue
                if field in ('mute','uniform'):items={'Ask':items}
                for pair,stats in items.items():
                    u=stats[b]
                    contrasts.append([w,field,pair,ci(u),u[3],f'{u[4]:+.4f}',f'{u[5]:+.4f}',u[6]])
                    if b==0 and len(stats)>2:
                        u=stats[2]
                        contrasts.append([w,field,'Δ '+pair,ci(u),u[3],f'{u[4]:+.4f}',f'{u[5]:+.4f}',u[6]])
        detail+=table(['Policy','Separation','True change','Map error','Effort'],[[name,*[f"{v[b][i]:.4f}" for v in z['Motor']['means'].values()]] for i,name in enumerate(NAMES[:5])])
        detail+=table(['Window','Decisions','Work','Energy'],counts)+table(['Policy','Mature','Utility','Payoff','Resting','Measured','Regret','Cosine','Level MSE','Delay hit','Port','Future MSE','Changed'],rows)
        detail+='<details><summary>Paired seed statistics</summary>'+table(['Window','Metric','Pair','Mean [95%]','Positive','Median','Minimum','Worst seed'],contrasts)+'</details></details>'
examples=[[json.loads((BASE/'examples'/path(s,k,d).with_suffix('.json').name).read_text()) for s in SEEDS] for k,d in cases.values()]
render(BASE,chart(),dict(examples=examples,names=NAMES,labels=labels),alt=chart(True),effects=effects,timing=timing,diag=diag,detail=detail)
