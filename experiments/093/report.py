from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
short=['S → Q · 8','Q → S · 8','S → Q · 32','Q → S · 32']
ink='#122e38';teal='#006e6a';rust='#b84425'
def chart(scene):
    rows=[v['cost'][scene] for v in Z.values()]
    names=['One','Idle'] if scene=='JointLate' else ['Private','Idle']
    title='New combination · settled' if scene=='JointLate' else 'Entire feedback outage'
    extent=max(max(abs(e) for e in r['Joint_'+name][1:3]) for r in rows for name in names)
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
            a=row['Joint_'+names[j]]
            p,lo,hi=map(scale,a[:3]);y+=16*j-8
            assert 100<lo<hi<515
            out+=line(lo,y,hi,y,c,2)+f'<circle cx="{p}" cy="{y}" r="5" fill="{c}"/>'
    return out+'</g></svg>'
def ci(v):return f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]'
def tab(rows,lab='Comparison'):return table([lab,*short],rows)
def terms(metric,rows):
    return tab([[name,*[ci(v[metric][w][key]) for v in Z.values()]] for name,w,key in rows])
late=[(key.replace('_',' vs '),'JointLate',key) for key in Z[LABELS[0]]['cost']['JointLate'] if '_' in key]
when=[(w+' · '+k,w,'Joint_'+k) for w in WINDOWS for k in ['Idle','Private','State','Stale']]
detail=tab([[w+' · '+name,*[f'{v["cost"][w]["mean"][j]:.4f}' for v in Z.values()]] for w in ('All','First','JointLate','ReturnLate','Early') for j,name in enumerate(NAMES)],'Absolute cost')
metadata=tab([['Recipient · before',*[f'{np.mean(v["before"]):.4f}' for v in Z.values()]],['Helper vs idle',*[ci(v['helpers']['saving']) for v in Z.values()]]]+[[name+' · active',*[f'{v["active"]["All"]["mean"][j]:.1%}' for v in Z.values()]] for j,name in enumerate(NAMES)],'Cost, saving or activity')
wins=tab([[w+' · '+key+' · '+label,*[f'{v["cost"][w]["Joint_"+key][i]:.4f}' if i in (4,5) else v['cost'][w]['Joint_'+key][i] for v in Z.values()]] for w,key in [('JointLate','One'),('JointLate','Idle'),('First','Idle'),('All','Idle')] for i,label in [(3,'wins / 16'),(4,'median'),(5,'worst'),(6,'seed')]],'Joint saving vs')
samples={};brief={}
for k,name in enumerate(LABELS):
    a=group(k);v=Z[name];key=str(k)
    samples[key]=[]
    for j in range(16):
        data={m:a[m][j].tolist() for m in ['times','input','goal','slope','action','y','plus','minus','groups','best']}
        data['coeff']=a['maps'][j,a['times'][j]//32].tolist()
        data['strength']=np.linalg.norm(a['weights'][j,1:].reshape(-1,16),axis=1).tolist()
        samples[key].append(data)
    brief[key]=dict(curves={m:v[m]['curve'] for m in ('cost','effect','active')},raw=v['cost']['JointLate']['raw'])
diag=json.loads((BASE/'diagnosis.json').read_text())
projection=tab([[win+' · '+m,*[f"{v[win][m]['projection'][0]:+.4f} · {v[win][m]['both'][0]:.1%}" for v in diag.values()]] for win in ('JointLate','ReturnLate','First') for m in ('Joint','State','One','Given')],'Projection · both positive')
render(BASE,chart('JointLate'),dict(samples=samples,brief=brief,names=NAMES),projection=projection,second=chart('All'),late=terms('cost',late),
       effect=terms('effect',late),when=terms('cost',when),detail=detail,metadata=metadata,wins=wins)
