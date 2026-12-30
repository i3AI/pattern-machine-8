from score import *
from reports.notebook import render,table
Z,R=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
short=['S → Q · 3','Q → S · 3','S → Q · 12','Q → S · 12']
ink='#122e38';teal='#006e6a';rust='#b84425'
def chart(sensory=False):
    title='Savings against sensory messages' if sensory else 'Savings against idling'
    names=['vs Sense','vs Next'] if sensory else ['Staggered','Together']
    out=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 526 317" width="526" height="317" role="img"><title>{title}</title><rect width="526" height="317" rx="8" fill="#edf2ee"/><g fill="{ink}" font-size="15" font-family="Arial,sans-serif">'
    def line(x,y,u,v,c='#c7d8d4',w=1):return f'<path d="M{x} {y}L{u} {v}" stroke="{c}" stroke-width="{w}"/>'
    def txt(x,y,t,size=15,anchor='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
    out+=txt(18,31,title,21)
    scale=lambda v:152+3120*v if sensory else 409+742*v
    for t in ([0,.02,.04,.06,.08,.1] if sensory else [-.4,-.3,-.2,-.1,0,.1]):
        x=scale(t);out+=line(x,78,x,277,ink if t==0 else '#c7d8d4')+txt(x,299,t,14,'middle')
    for j,c in enumerate([teal,rust]):
        x=21+j*221;out+=line(x,56,x+24,56,c,4)+txt(x+34,62,names[j])
        for h,(label,v) in enumerate(zip(short,Z.values())):
            y=105+h*47
            if not j:out+=txt(16,y+5,label)
            a=v['Stagger' if sensory else schedules[j]]['cost']['Changed'][key(0,j+1 if sensory else 12)]
            p,lo,hi=map(scale,a[:3]);y+=16*j-8
            assert 100<lo<hi<515
            out+=line(lo,y,hi,y,c,2)+f'<circle cx="{p}" cy="{y}" r="5" fill="{c}"/>'
    return out+'</g></svg>'
def ci(a):return f'{a[0]:+.4f} [{a[1]:+.4f}, {a[2]:+.4f}]'
def tab(rows,lab='Method'):return table([lab,*short],rows)
def results(terms):
    return tab([[name,*[ci(v[s][field][w][k]) for v in Z.values()]] for name,s,field,w,k in terms],'Effect versus')
def absolute(s,field,w):
    return tab([[name,*[f'{v[s][field][w]["mean"][i]:.5f}' for v in Z.values()]] for i,name in enumerate(NAMES)])
when=results([(s+' · '+w,s,'cost',w,'Effect_Idle') for s in schedules for w in ['All','Early','Changed','Late']])
against=results([(m,'Stagger','cost','Changed','Effect_'+m) for m in NAMES[1:12]])
eff=results([(m,'Stagger','effect','Changed','Effect_'+m) for m in NAMES[1:12]])
across=results([(m+' · '+field,'Stagger',field,'All','Effect_'+m) for m in ['EffectFixed','Next','Sense'] for field in ['cost','effect']])
wins=tab([[q+' · '+metric,*[f'{v[q]["cost"]["Changed"]["Effect_Idle"][ix]:.4f}' if ix in (4,5) else v[q]['cost']['Changed']['Effect_Idle'][ix] for v in Z.values()]]
          for q in schedules for ix,metric in [(3,'wins / 16'),(4,'median'),(5,'worst'),(6,'worst seed')]],'Effect saving vs Idle')
contrast=tab([['Staggered less Together',*[ci(v['contrast'][0]) for v in Z.values()]]],'Change in savings')
stability=tab([[q+' · '+lab,*[f'{v[q][field]["Late"]["mean"][0]:.5f}' for v in Z.values()]] for q in schedules for field,lab in
              [('disagreement','disagreement'),('power','power'),('old','old diagnostic'),('fresh','recent diagnostic')]],'Effect · late')
repair=tab([[lab,*[f'{v["mean"][i]:.4f}' for v in R.values()]] for i,lab in enumerate(['Repair','Shift','Identity'])]+
           [[lab,*[ci(v[k]) for v in R.values()]] for k,lab in [('Identity','vs Identity'),('Shift','vs Shift'),('Idle','vs Idle'),('EffectIdentity','Effect error vs Identity')]],'Cost or saving')
samples={};brief={}
for j,name in enumerate(labels):
    for p,s in enumerate(schedules):
        a=group(j*2+p);q=Z[name][s];k=str(2*j+p)
        samples[k]=[{m:a[m][h].tolist() for m in ['times','goal','msg','action','base','slope','y','plus','minus']} for h in range(16)]
        brief[k]=dict(curves={f:q[f]['line'] for f in ['cost','effect','both']},raw=q['cost']['Changed']['raw'])
render(BASE,chart(),dict(names=NAMES,samples=samples,brief=brief),second=chart(True),wins=wins,when=when,contrast=contrast,
       before=absolute('Stagger','cost','Before'),stagger=absolute('Stagger','cost','Changed'),together=absolute('Together','cost','Changed'),
       against=against,eff=eff,across=across,stability=stability,repair=repair)
