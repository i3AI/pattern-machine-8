from diagnose import *
from reports.notebook import render,table
z=json.loads((BASE/'summary.json').read_text())
cases={c+str(d):f'{c} · {d}' for d,c in JOBS}
ink,teal,red,blue='#122e38','#006e6a','#b84425','#536f94'
def svg(title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 346" width="540" height="346" role="img"><title>{title}</title><rect width="540" height="346" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'+txt(18,31,title,20)
def txt(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,col,width=1):
    return f'<path d="{path}" stroke="{col}" stroke-width="{width}" fill="none"/>'
extra=json.loads((BASE/'extra.json').read_text())
def plot(alt):
    if alt:
        s=svg('How quickly did evidence help?')
        y=lambda v:288-v*135
        x=lambda j:52+14.9*j
        for t in [0,.5,1,1.5]:
            s+=txt(36,y(t)+6,f'{t:g}',14,'end')+line(f'M52 {y(t)}H515','#bed0cc')
        for j in (1,8,16,24,32):s+=txt(x(j-1),308,j,14,'middle')
        curve=np.array(z['Ring36']['curve'])[0,:,:,0]
        for i,(j,col) in enumerate([(0,teal),(2,red),(6,blue)]):
            u=18+i*172
            s+=line(f'M{u} 56h23',col,4)+txt(u+30,62,PROBES[j],16)
            s+=line('M'+'L'.join(f'{x(q)} {y(v)}' for q,v in enumerate(curve[:,j])),col,3)
        return s+txt(284,336,'Step in the matched test · Ring, 36 motors',15,'middle')+'</g></svg>'
    s=svg('When did combining memories help?')
    x=lambda v:175+v*555
    for i,(txt_,col) in enumerate([('Matched test',teal),('Full lifetime',red)]):
        u=18+i*230
        s+=line(f'M{u} 56h23',col,5)+txt(u+32,62,txt_,16)
    for v in [-.1,0,.1,.2,.3,.4,.5,.6]:
        s+=line(f'M{x(v)} 78V296',ink if v==0 else '#bed0cc')+txt(x(v),315,f'{v:g}',14,'middle')
    for i,(key,label) in enumerate(cases.items()):
        y=103+55*i
        s+=txt(10,y+5,label,15)
        for j,(name,col) in enumerate([('JointTest',teal),('Lifetime',red)]):
            a,l,h=z[key][name+'Cost']['diff']['Whole-Compose'][:3]
            t=y+(j-.5)*17
            s+=line(f'M{x(0)} {t}H{x(a)}',col,11)+line(f'M{x(l)} {t}H{x(h)}M{x(l)} {t-4}v8M{x(h)} {t-4}v8',ink,1.5)
    return s+txt(298,336,'Whole minus Compose · mean cost per step',15,'middle')+'</g></svg>'

def diff(q):return f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'
def value(k,w,m='Compose'):return f"{z[k][w]['stats'][m][0]:.3f}"
def short():
    return table(['Law · motors','Compose','Convex','Whole','Direct','Parts','Known','Idle','Whole − Compose [95%]'],
      [[label,*[value(k,'JointTestCost',m) for m in PROBES],diff(z[k]['JointTestCost']['diff']['Whole-Compose'])] for k,label in cases.items()])
def details():
    def body(k,label):
        keys=['JointTestFirstCost','JointTestNextCost','JointTestLateCost','JointTestMSE','OtherTestCost','OtherTestMSE']
        return '<h3>'+label+'</h3>'+table(['Matched','First','2–8','9–32','Joint MSE','Unrelated','Unrelated MSE'],
          [[m,*[value(k,q,m) for q in keys]] for m in PROBES])+table(
           ['Live','Lifetime','Before','Joint 32','Joint 128','Joint late','X 32','X late','D 32','D late','A late','Lifetime MSE'],
           [[m,*[value(k,q+'Cost',m) for q in ('Lifetime','Before','JointStart','JointEarly','JointLate','XStart','XLate','DStart','DLate','ALate')],value(k,'LifetimeMSE',m)] for m in NAMES])
    return ''.join(body(k,label) for k,label in cases.items())
def long():
    return table(['Law · motors','Compose','Whole','Idle','Joint start [95%]','Lifetime [95%]'],
     [[label,*[value(k,'LifetimeCost',m) for m in ['Compose','Whole','Idle']],*[diff(z[k][key+'Cost']['diff']['Whole-Compose']) for key in ('JointStart','Lifetime')]] for k,label in cases.items()])
def more():
    return table(['Law · motors','Joint MSE saved','Unrelated cost saved','Specificity [95%]'],
     [[label,*[diff(z[k][key]['diff']['Whole-Compose']) for key in ['JointTestMSE','OtherTestCost']],diff(z[k]['Specific'])] for k,label in cases.items()])
def diag():
    return table(['Law · motors','History','Joint start','Joint late','Lifetime','Lifetime MSE saved'],
     [[label,m,*[diff(extra[k][w+m]['stats']) for w in ['JointStartCost','JointLateCost','LifetimeCost','LifetimeMSE']]] for k,label in cases.items() for m in ('Compose','Whole')])
def capacity():
    return table(['Law · motors','Width','Entries at test¹','Entries by end¹','Joint weight sum²','Unrelated weight sum²'],
     [[label,f"{np.mean(z[k]['width']):.2f}",*[f'{x:.2f}' for x in np.mean(z[k]['admissions'],0)[:,0]],*[f'{x:.2f}' for x in np.mean(z[k]['mass'],0)[:,0]]] for k,label in cases.items()])
def memory(r,t):
    origin=['Practice']+['Empty']*5
    for j,slot in enumerate(r['admitted'][:t//32,0]):
        if slot>=0:
            a=max(0,j*32-128);b=j*32-1
            i,l=np.searchsorted(r['limits'],[a,b],side='right')-1
            origin[slot]=f'{a}–{b} · '+', '.join(LABELS[x] for x in ORDER[i:l+1])
    return origin
def collect():
    streams={}
    for p,c in JOBS:
        data=streams[c+str(p)]=[]
        for seed in SEEDS:
            r=load(seed,p,c);a=draw(seed,p)
            def pack(label,t,ix,goal,cmd,prefix):
                x,y,pred,cost,w=[r[prefix+key][ix] for key in ['x','y','pred','loss','weights']] if prefix else [r[k][ix] for k in ['x','y','pred']]+[r['loss'][t],r['weights'][t]]
                np.testing.assert_allclose(((y-goal)**2).mean(1)+.05*(cmd*cmd).sum(1)/len(goal),cost[:,0])
                return dict(label=label,t=int(t),x=x.tolist(),y=y.tolist(),pred=pred.tolist(),cost=cost[:,0].tolist(),goal=goal.tolist(),
                            weights=w[0].tolist(),movement=np.linalg.norm(cmd,axis=1).tolist())
            live=[]
            commands=r['cmd'][r['ticks']] if 'cmd' in r else r['example_cmd']
            for j,t in enumerate(r['ticks']):
                i=np.searchsorted(a['limits'],t,side='right')-1
                live.append(dict(**pack(f'{t} · {LABELS[ORDER[i]]} / {i+1}',t,j,a['goal'][t],commands[j],''),origin=memory(r,t)))
            views=[live]
            for b in range(2):
                for g in range(4):
                    views.append([pack(str(t+1),t+1,(b,g,t),a['pg'][g,t],r['probe_cmd'][b,g,t],'probe_') for t in [0,1,7,15,21,31]])
            data.append(dict(seed=seed,views=views,origin=memory(r,T)))
    return dict(live=NAMES,test=PROBES,cases=streams)
if __name__=='__main__':
    render(BASE,plot(False),collect(),alt=plot(True),short=short(),long=long(),more=more(),details=details(),diag=diag(),capacity=capacity())
