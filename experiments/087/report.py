from score import *
from reports.notebook import render,table
Z,D=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
labels=[('Tone' if d else 'Motion')+f' · {k}' for k,d in cases.values()]
ink='#122e38';teal='#006e6a';red='#b84425';blue='#596b97'
def line(x,y,b,c,w=1):
    return f'<path d="M{x} {y}H{b}" stroke="{c}" stroke-width="{w}"/>'
def label(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
def chart(track=False):
    title='Which reserve did the actor find?' if track else 'Gain from reinterpreting old readings'
    out=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 312" width="520" height="312" role="img"><title>{title}</title><rect width="520" height="312" rx="8" fill="#edf2ee"/><g font-family="Arial,sans-serif" fill="{ink}">'+label(18,30,title,21)
    for i,v in enumerate(['8 readings','32 readings'] if track else ['All active decisions','After both changes']):
        x=21+i*225
        out+=line(x,57,x+24,[teal,red][i],4)+label(x+34,62,v)

    if track:
        for v in [-1,-.5,0,.5,1]:
            y=167-84*v
            out+=line(52,y,495,ink if not v else '#c9d8d4')+label(43,y+5,v,14,'end')
        for t in [0,2304,4352,5120]:
            x=52+t/5120*443
            out+=label(x,278,t,14,'middle')+f'<path d="M{x} 77V256" stroke="#8b9e97" stroke-dasharray="3 4"/>'
        out+=label(266,301,'Decision',14,'middle')
        for k,c in [(8,teal),(32,red)]:
            vals=[]
            for d in [0,1]:
                for seed in SEEDS:
                    r=read(seed,k,d)
                    vals.append(measures(r)['align'][0,:END:B])
            pathdata=' '.join(f'{52+443*(j+i)/80:.2f},{167-84*v:.2f}' for j,v in enumerate(np.mean(vals,axis=0)) for i in (0,1))
            out+=f'<polyline points="{pathdata}" stroke="{c}" stroke-width="2.4" fill="none"/>'
    else:
        for v in [0,.25,.5,.75,1,1.25]:
            x=118+v*290
            out+=f'<path d="M{x} 79V269" stroke="#c9d8d4"/>'+label(x,291,v,14,'middle')
        for j,(lab,z) in enumerate(zip(labels,Z.values())):
            y=102+47*j
            out+=label(16,y+5,lab)
            for w,dy,c in [('Active',-8,teal),('Both',8,red)]:
                mid,lo,hi=[118+290*v for v in z[w]['utility']['RecodeCarry'][:3]]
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

effects=comparison([(w+' · '+p,w,'utility',p) for w in ['Active','Novel'] for p in ['GivenGreedy','RecodeGreedy','RecodeCarry','RecodeWide','RecodePredict','RecodeEffect','RecodeMispaired','RecodeGiven']]+[
    ('Changes · RecodeCarry','Both','utility','RecodeCarry')]+[(w+' · '+label,w,metric,name) for w in ['Active','Novel'] for label,metric,name in [('payoff','payoff','RecodeGreedy'),('error saved','deviation','RecodeGreedy'),('alignment','align','Recode')]])
timing=comparison([(w,w,'utility','RecodeGreedy') for w in ['Start','Familiar','First','Switch','EarlyB','LateB','Return','EarlyA','LateA','Both','Release','EarlyRelease']]+[
    ('Updated · memory','Updated','mute'),('Release · port','Release','uniform')])
diag=table(['Window · statistic',*labels],[[w+' · '+metric,*[ci(z[w][metric]) for z in D.values()]] for w in ['Active','LateB','LateA'] for metric in ['flip','changed','cos','oriented','gain']])
detail=''
for lab,(key,z) in zip(labels,Z.items()):
    detail+=f'<details><summary>{lab} · all trajectories and contrasts</summary>'
    rows=[];contrasts=[];counts=[]
    for w,v in z.items():
        a=v['means']
        counts.append([w,sum(v['raw']['count']),f"{a['work']:.4f}",f"{a['energy']:.3f}"])
        for i,name in enumerate(NAMES):
            rows.append([w+' · '+name,sum(np.array(v['raw']['mature'])[:,i]),*[f'{a[m][i]:.4f}' for m in ['utility','payoff','deviation','regret','align','level','hit','port','forecast','changed']]])
        for metric in ['utility','payoff','deviation','align','mute','uniform']:
            if metric not in v:continue
            for pair,stat0 in (v[metric].items() if isinstance(v[metric],dict) else [('',v[metric])]):
                contrasts.append([w,metric,pair,ci(stat0),stat0[3],f'{stat0[4]:+.4f}',f'{stat0[5]:+.4f}',stat0[6]])
    for w,v in D[key].items():
        for metric in ['flip','changed','cos','oriented','gain']:
            u=v[metric];contrasts.append([w,metric,'Sign check',ci(u),u[3],f'{u[4]:+.4f}',f'{u[5]:+.4f}',u[6]])
    detail+=table(['Window','Decisions','Work','Energy'],counts)+table(['Policy','Mature','Utility','Payoff','Deviation','Regret','Cosine','Level MSE','Delay hit','Port','Future MSE','Changed'],rows)
    detail+='<details><summary>Paired seed statistics</summary>'+table(['Window','Metric','Pair','Mean [95%]','Positive','Median','Minimum','Worst seed'],contrasts)+'</details></details>'
examples=[[json.loads((BASE/'examples'/path(s,k,d).with_suffix('.json').name).read_text()) for s in SEEDS] for k,d in cases.values()]
widths=table(['Recode · width effect','Motion first','Tone first'],[
    [w+' · '+metric,*[ci(stat(np.array(Z[order+'32'][w]['raw'][metric])[:,0]-np.array(Z[order+'8'][w]['raw'][metric])[:,0])) for order in ('Motion','Tone')]]
    for w in ['Active','Novel'] for metric in ['align','utility']])
render(BASE,chart(),dict(examples=examples,names=NAMES,labels=labels),alt=chart(True),effects=effects,timing=timing,diag=diag,detail=detail,widths=widths)
