from score import *
from reports.notebook import render,table
Z,D=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
labels=[('Tone' if d else 'Motion')+f' · {k*3//4}' for k,d in cases.values()]
ink='#122e38';teal='#006e6a';red='#b84425';blue='#596b97'
def line(x,y,b,c,w=1):
    return f'<path d="M{x} {y}H{b}" stroke="{c}" stroke-width="{w}"/>'
def label(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
def chart(track=False):
    title='Which delay does the actor use?' if track else 'Utility gained over Greedy'
    out=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 312" width="520" height="312" role="img"><title>{title}</title><rect width="520" height="312" rx="8" fill="#edf2ee"/><g font-family="Arial,sans-serif" fill="{ink}">'+label(18,30,title,21)
    for i,v in enumerate(['Mean horizon','True delay'] if track else ['All active decisions','New requests']):
        x=21+i*225
        out+=line(x,57,x+24,[teal,red][i],4)+label(x+34,62,v)
    if track:
        a=np.array([read(s,k,d)['horizon'][0].reshape(96,64) for k,d in cases.values() for s in SEEDS]).mean((0,2))
        true=np.repeat([3,7,3],[24,32,40])
        for v in [1,3,5,7]:
            y=282-v*25
            out+=line(39,y,494,'#c9d8d4')+label(22,y+5,v)
        for t in [0,1536,3072,4608,6144]:
            out+=label(39+t/6144*455,281,t,14,'middle')
        out+=label(266,302,'Decision',14,'middle')
        for points,color in [(true,red),(a,teal)]:
            pathdata=' '.join(f'{39+455*(j+i)/96:.2f},{282-v*25:.3f}' for j,v in enumerate(points) for i in (0,1))
            out+=f'<polyline points="{pathdata}" stroke="{color}" stroke-width="{5 if color==red else 2.6}" fill="none"/>'
    else:
        for v in [0,.5,1,1.5,2]:
            x=118+v*183
            out+=f'<path d="M{x} 79V269" stroke="#c9d8d4"/>'+label(x,291,v,14,'middle')
        for j,(lab,z) in enumerate(zip(labels,Z.values())):
            y=102+47*j
            out+=label(16,y+5,lab)
            for w,dy,c in [('Active',-8,teal),('Novel',8,red)]:
                mid,lo,hi=[118+183*v for v in z[w]['utility']['ReturnGreedy'][:3]]
                out+=line(lo,y+dy,hi,c,2)+f'<circle cx="{mid}" cy="{y+dy}" r="5" fill="{c}"/>'
    return out+'</g></svg>'
def ci(s):return f'{s[0]:+.3f} [{s[1]:+.3f}, {s[2]:+.3f}]'
def comparison(entries):
    rows=[]
    for name,w,*keys in entries:
        def lookup(z):
            a=z[w]
            for key in keys:a=a[key]
            return ci(a)
        rows.append([name,*map(lookup,Z.values())])
    return table(['Paired difference',*labels],rows)
effects=comparison([(w+' · '+p,w,'utility',p) for w in ['Active','Novel'] for p in ['ReturnGreedy','ReturnNext','ReturnSwap','ReturnEmpty','ReturnExpect','ReturnDirect','ReturnPhysics','PhysicsGreedy']]+[
    ('Active · payoff','Active','payoff','ReturnGreedy'),('Novel · payoff','Novel','payoff','ReturnGreedy'),
    ('Novel · error saved','Novel','deviation','ReturnGreedy'),('Active · gap MSE saved','Active','gap','Return')])
timing=comparison([(w,w,'utility','ReturnGreedy') for w in ['Familiar','First','Long','LateLong','LateShort','Slower','Faster','Release','EarlyRelease']]+[
    ('Updated · memory','Updated','mute'),('Release · port','Release','uniform')])
diag=table(['Return vs zero',*labels],[[name,*[ci(z[w][metric]) for z in D.values()]] for name,w,metric in [
    ('Novel utility','Novel','utility'),('Payoff','Novel','payoff'),('Error saved','Novel','deviation'),('Signed level','Novel','tracking'),
    ('Opening utility','Opening','utility'),('Settled utility','Settled','utility')]])
detail=''
for lab,(key,z) in zip(labels,Z.items()):
    detail+=f'<details><summary>{lab} · all trajectories and contrasts</summary>'
    rows=[];contrasts=[];counts=[]
    for w,v in z.items():
        a=v['means']
        counts.append([w,sum(v['raw']['count']),f"{a['work']:.4f}",f"{a['energy']:.3f}"])
        for i,name in enumerate(NAMES):
            rows.append([w+' · '+name,sum(np.array(v['raw']['mature'])[:,i]),*[f'{a[m][i]:.4f}' for m in ['utility','payoff','deviation','regret','exact','before','portHit','forecast','gapPower','gapError']]])
        for metric in ['utility','payoff','deviation','gap','mute','uniform']:
            if metric not in v:continue
            for pair,stat0 in (v[metric].items() if isinstance(v[metric],dict) else [('',v[metric])]):
                contrasts.append([w,metric,pair,ci(stat0),stat0[3],f'{stat0[4]:+.4f}',f'{stat0[5]:+.4f}',stat0[6]])
    for w,v in D[key].items():
        for metric in ['utility','payoff','deviation','tracking']:
            u=v[metric];contrasts.append([w,metric,'ReturnZero',ci(u),u[3],f'{u[4]:+.4f}',f'{u[5]:+.4f}',u[6]])
    detail+=table(['Window','Decisions','Work','Energy'],counts)+table(['Policy','Mature','Utility','Payoff','Deviation','Regret','Exact','Before','Port','Forecast','Gap²','Gap MSE'],rows)
    detail+='<details><summary>Paired seed statistics</summary>'+table(['Window','Metric','Pair','Mean [95%]','Positive','Median','Minimum','Worst seed'],contrasts)+'</details></details>'
examples=[[json.loads((BASE/'examples'/path(s,k,d).with_suffix('.json').name).read_text()) for s in SEEDS] for k,d in cases.values()]
render(BASE,chart(),dict(examples=examples,names=NAMES,labels=labels),alt=chart(True),effects=effects,timing=timing,diag=diag,detail=detail)
