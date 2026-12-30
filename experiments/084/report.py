from score import *
from reports.notebook import render,table
Z,D=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
labels=[('Tone' if d else 'Motion')+f' · {k*3//4}' for k,d in cases.values()]
ink='#122e38';teal='#006e6a';red='#b84425';blue='#596b97'
def line(x,y,b,c,w=1):
    return f'<path d="M{x} {y}H{b}" stroke="{c}" stroke-width="{w}"/>'
def label(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
def chart(probe=False):
    title='What could the history reveal?' if probe else 'Was it worth choosing a sensor?'
    series=['Dual','All labels','Given family'] if probe else ['New object','Whole life']
    colors=[teal,blue,red]
    s=f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="348" viewBox="0 0 540 348" role="img"><title>{title}</title><rect width="540" height="348" rx="8" fill="#edf3ef"/><g font-family="Arial,sans-serif" fill="{ink}">'+label(16,31,title,20)
    for i,name in enumerate(series):
        u=20+155*i
        s+=line(u,57,u+20,colors[i],8)+label(u+28,62,name,16)
    x=lambda v:130+375*v if probe else 245+2600*v
    for v in ([0,.25,.5,.75,1] if probe else [-.04,0,.04,.08]):
        c=ink if v==(.25 if probe else 0) else '#bacdc9'
        s+=f'<path d="M{x(v)} 78V287" stroke="{c}"/>'+label(x(v),307,f'{v:.0%}' if probe else f'{v:.2f}',14,'middle')
    for i,(key,name) in enumerate(zip(cases,labels)):
        y=104+52*i;s+=label(115,y+5,name,15,'end')
        if probe:
            for j,m in enumerate([0,2,1]):
                v=D[key]['First']['means'][0][m]
                s+=line(x(0),y-12+j*12,x(v),colors[j],9)
        else:
            for j,period in enumerate(['First','Life']):
                v,l,h=Z[key][period]['Linked']['Random'][:3];cy=y-8+16*j
                s+=line(x(0),cy,x(v),colors[j],12)+line(x(l),cy,x(h),ink,1.3)
                for a in (l,h):s+=f'<path d="M{x(a)} {cy-4}v8" stroke="{ink}"/>'
    return s+label(270,333,'Useful sensor on the first choice' if probe else 'Payoff gained over Random per choice',16,'middle')+'</g></svg>'
def ci(v):return f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]'
rows=[]
for w,cmp,cond in [('First',c,'Linked') for c in ['ToldBare','Bare','Random','Uniform','Delay','Reverse','Flat','Reward','Silence']]+[('First','Random','Difference'),('Short','Uniform','Linked'),('Long','Uniform','Linked'),('Life','Bare','Linked'),('Life','Random','Linked'),('Life','Reward','Linked'),('Life','Flat','Linked'),('Updated','Forget','Linked'),('Updated','Silence','Linked'),('EarlyChange','Bare','Linked'),('EarlyReturn','Bare','Linked'),('Return','Bare','Linked'),('Life','Bare','Private')]:
    title='Told over Bare' if cmp=='ToldBare' else 'Dual over '+cmp
    rows.append([w+' · '+title+(' · '+cond if cond!='Linked' else '')]+[ci(v[w][cond][cmp]) for v in Z.values()])
main=table(['Window and comparison']+labels,rows)
detail='';examples=[]
for key,(k,d) in cases.items():
    rows=[]
    for w,z in Z[key].items():
        u=z['means']
        for j,cond in enumerate(('Linked','Private')):
            rows.append([cond+' · '+w,sum(z['raw']['count']),f"{u['work']:.3f}",f"{u['energy']:.2f}"]+
                [f"{u['regret'][j][i]:.4f} / {u['payoff'][j][i]:.4f} / {u['mse'][j][i]:.4f}" for i in range(11)])
    detail+='<details><summary>'+labels[len(examples)]+' families</summary>'+table(['Period','Count','Work','Energy']+NAMES,rows)
    detail+=table(['Period']+[NAMES[i] for i in (0,1,2,4,5,6,7)],[[cond+' · '+w]+[f"{z['means']['hit'][j][i]:.1%}" for i in (0,1,2,4,5,6,7)] for w,z in Z[key].items() for j,cond in enumerate(['Linked','Private'])])+'</details>'
    examples.append([json.loads((BASE/'examples'/path(s,k,d).with_suffix('.json').name).read_text()) for s in SEEDS])
diagnostic=table(['Setting','Window','Dual','Family','All labels','Constant'],[[l,w]+[' / '.join([f'{u:.1%}',f'{v:.1%}',f'{e:.3f}']) for u,v,e in zip(*x['means'])] for l,z in zip(labels,D.values()) for w,x in z.items()])
def options(a):return ''.join(f'<option value="{i}">{s}</option>' for i,s in enumerate(a))
rawnames=NAMES[:9]+['Silence']+['Force '+str(i+1) for i in range(4)]
render(BASE,chart(),dict(examples=examples,names=rawnames),alt=chart(True),main=main,detail=detail,diagnostic=diagnostic,settings=options(labels),seeds=options(SEEDS),models=options(rawnames))
