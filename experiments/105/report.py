from score import *
from reports.notebook import render,table,bars
Z=json.loads((BASE/'summary.json').read_text())
def ci(a):
    return f"{100*a['mean']:.1f} [{100*a['lo']:.1f}, {100*a['hi']:.1f}]"
def records(i):
    s=load(i);data={k:s[k].tolist() for k in ('x','p','y','t')};data['trials']=[]
    for v in range(3):
        for start,end in ((0,32),(32,160)):
            sl=slice(v*160+start,v*160+end)
            labels=s['label'][sl]
            trials=[]
            for a,g in np.argwhere(labels[...,0]!=labels[...,1]):
                pos=int(a+sl.start)
                raw=s['cases'][:,pos,g]
                # Keep full precision for the signs and comparisons, including ties.
                values=np.stack([raw[:,0,1],raw[:,2,1],raw[:,4,1],raw[:,4,4],
                    (raw[:,0,2]-raw[:,0,3])/2,(raw[:,2,2]-raw[:,2,3])/2,
                    (raw[:,4,2]-raw[:,4,3])/2,(raw[:,4,5]-raw[:,4,6])/2],1)
                assert (values!=0).all() and (abs(values[:,2::4])!=abs(values[:,3::4])).all()
                trials.append([int(s['origin'][pos]),int(g),s['label'][pos,g,:4].tolist(),values])
            assert trials
            def wrong(r):
                _,_,(x,y,c,z),v=r
                d,e=v[0,2:4]
                return (abs(d)>abs(e))!=(c>0)
            bad=next((j for j,r in enumerate(trials) if wrong(r)),None)
            ids=[0,len(trials)//2,len(trials)-1]
            if bad is not None:ids.append(bad)
            chosen=[]
            for j in dict.fromkeys(ids):
                t,g,label,array=trials[j]
                chosen.append(dict(t=t,group=g,lab=label,v=array.astype(str).tolist(),miss=bool(wrong(trials[j]))))
            data['trials'].append(chosen)
    return data
def main():
    rows=[];paired=[];history=[];scale=[];gaps=[];live=[];swaps=[]
    for n in (16,80):
        r=Z[str(n)];u=r['probe']['Primary']
        for m,name in enumerate(NAMES):
            rows.append([n,name,*[ci(u[k][m]) for k in KEYS[:4]]])
            swaps.append([n,name,*[f"{u[k][m]['mean']:.1%}" for k in KEYS[4:10]]])
        for j in (0,3):
            for k in KEYS[:3]:
                paired.append([n,NAMES[j],k,ci(u[k+' excess'][j]),*[ci(u[k+' '+NAMES[j]][h]) for h in [1,2,4,3-j]]])
                gaps.append([n,NAMES[j],k,ci(u[k][j]),ci(u[k+' finite'][j]),ci(u[k+' gap'][j]),ci(u[k+' disagreement'][j])])
        for name in ['First early','First late','Long early','Long late','Return early','Return late']:
            e=r['probe'][name]
            history.append([n,name,*[ci(e[k][0]) for k in KEYS[:4]],ci(e['Source'][3])])
        for name in ['First late','Long late','Return entry','Return late','Short late','Text','Ink','Life']:
            a=r['live'][name]
            live.append([n,name,*[f"{a['loss']['mean'][m]:.4f} / {a['sign']['mean'][m]:.1%}" for m in range(5)]])
    for k in KEYS[:4]:scale.append([k,*[ci(a) for a in Z['growth'][k]]])
    def plot(name,title):
        a=[(str(n)+' · '+NAMES[j],Z[str(n)]['probe'][name]['Source'][j]['mean'],('#006e6a','#ae4a2a','#506575')[t]) for n in (16,80) for t,j in enumerate((0,4,3))]
        return bars(title,a,percent=True).replace('</g></svg>', '<path d="M359.8 42V280" stroke="#122e38" stroke-width="1.8" stroke-dasharray="4 4"/></g></svg>')
    render(BASE,plot('Primary','Four links · goal reached'),dict(z=Z,s=[records(i) for i in range(24)],names=NAMES),
        other=plot('Long late','Eight links · goal reached'),
        score=table(['Sites','Learner','Recovery','Selector','Source','Short'],rows),
        paired=table(['Sites','Learner','Question','vs reference','vs Pulse','vs Mute','vs Linear','vs other¹'],paired),
        swaps=table(['Sites','Learner','Recover all','Selector all','Correct source','Swap sign','Flip address','Swap recovery'],swaps),
        gaps=table(['Sites','Learner','Question','Gradient','Finite','Finite − gradient','Disagree'],gaps),
        history=table(['Sites','Visit','Recovery','Selector','Source','Short','Global source'],history),
        scale=table(['Question',*NAMES],scale),
        live=table(['Sites','Window',*NAMES],live))
if __name__=='__main__':main()
