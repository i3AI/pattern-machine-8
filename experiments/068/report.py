from score import *
from reports.notebook import render,table
z=json.loads((BASE/'summary.json').read_text())
cases={c+str(d):f'{c} first · {d}' for d,c in JOBS}
ink,teal,red,blue='#122e38','#006e6a','#b84425','#536f94'
def svg(title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 346" width="540" height="346" role="img"><title>{title}</title><rect width="540" height="346" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'+txt(18,31,title,20)
def txt(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,col,width=1):
    return f'<path d="{path}" stroke="{col}" stroke-width="{width}" fill="none"/>'
other=json.loads((BASE/'contrast.json').read_text())
def plot(action):
    title='Did the learned directions lower joint cost?' if action else 'Did they predict the second panel better?'
    s=svg(title)
    x=lambda x:140+(x-low)*363/(high-low)
    if action:
        low,high=-.1,.125
        ticks=[-.1,-.05,0,.05,.1]
        labels=['Changing sensor','Fixed sensor*']
    else:
        low,high=-.05,.8
        ticks=[0,.2,.4,.6,.8]
        labels=['vs random directions','vs first task only']
    for j,(m,col) in enumerate(zip(labels,[teal,red])):
        a=16+251*j
        s+=line(f'M{a} 57h22',col,6)+txt(a+29,62,m,16)
    for q in ticks:
        u=x(q)
        s+=line(f'M{u} 80V299',ink if q==0 else '#bfcec9')+txt(u,321,f'{q:g}',15,'middle')
    for i,(k,label) in enumerate(cases.items()):
        y=104+56*i
        s+=txt(12,y+7,label,15)
        if action:
            a=[z[k]['JointJoint']['diff']['Random-Effects'],other[k]['Fixed']['diff']['Random-Effects']]
        else:a=[z[k]['JointReadB']['diff'][m+'-Effects'] for m in ('Random','First')]
        for j,(stat,col) in enumerate(zip(a,[teal,red])):
            v,l,h=stat[:3];b=y+(j-.5)*16
            s+=line(f'M{x(0)} {b}H{x(v)}',col,11)+line(f'M{x(l)} {b}H{x(h)}M{x(l)} {b-4}v8M{x(h)} {b-4}v8',ink,1.5)
    return s+txt(320,340,'Cost saved vs random' if action else 'Mean squared error saved',13,'middle')+'</g></svg>'
def diff(q):
    a,l,h=q[:3];return f'{a:+.3f} [{l:+.3f}, {h:+.3f}]'
def performance():
    return table(['First law · motors','Kept','B coverage','Joint cost','Saving vs Random [95%]','Fixed sensor* [95%]'],
        [[label,f'{z[k]["Width"]["stats"]["Effects"][0]:.2f}',f'{z[k]["SpanB"]["stats"]["Effects"][0]:.1%}',
          f'{z[k]["JointJoint"]["stats"]["Effects"][0]:.3f}',diff(z[k]['JointJoint']['diff']['Random-Effects']),diff(other[k]['Fixed']['diff']['Random-Effects'])] for k,label in cases.items()])
def details():
    keys=['Width','SpanA','SpanB','BeforeA','JointJoint','JointA','JointB','GapJoint','ReturnA','JointReadA','JointReadB']
    return ''.join('<h3>'+label+'</h3>'+table(['Method','Kept','Covers A','Covers B','Before','Joint','A','B','Gap','Return','A MSE','B MSE','Fixed*'],
        [[m,*[f'{z[k][name]["stats"][m][0]:.3f}' for name in keys],f'{other[k]["Fixed"]["stats"][m][0]:.3f}'] for m in NAMES]) for k,label in cases.items())
def collect():
    data={}
    for p,c in JOBS:
        key=c+str(p);caseset=data[key]=[]
        for i,s in enumerate(SEEDS):
            r=load(s,p,c);a=draw(s,p)
            t=r['ticks']
            mat=a['maps'][((t>=L)&(t<H)).astype(int)]
            test=rows(a['test'][t],mat)+a['nt'][t]
            target=(a['test'][t]@a['panel']).reshape(len(t),2,4)
            np.testing.assert_allclose(((r['common']-target[:,None])**2).mean(3),r['loss'][t-G,:,3:5])
            fields={k:r[k].tolist() for k in ('ticks','x','y','pred','common','gain')}
            fields['gain']=[f'{v:+.5g}' for v in r['gain']]
            fields.update(seed=s,mask=a['mask'][t].tolist(),test=test.tolist(),target=target.tolist(),
                          cost=[r['loss'][j-G,:,2 if J<=j<T else 0].tolist() for j in t],
                          movement=np.linalg.norm(r['cmd'][t-G] if 'cmd' in r else r['example_cmd'],axis=-1).tolist(),
                          width=z[key]['Width']['raw'][i],span=[z[key][name]['raw'][i] for name in ('SpanA','SpanB')])
            caseset.append(fields)
    return dict(models=NAMES,cases=data)
if __name__=='__main__':
    render(BASE,plot(True),collect(),alt=plot(False),main=performance(),details=details())
