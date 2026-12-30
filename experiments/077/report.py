from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
X=json.loads((BASE/'diagnosis.json').read_text())
cases={name+str(k):f'{name} · {k}' for k in SIZES for name in DOM}
teal,red,blue,ink='#006e6a','#b84425','#536f94','#122e38'
def tx(x,y,t,size=15,anc='start',col=ink):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anc}" fill="{col}">{t}</text>'
def ln(d,c,w=1):
    return f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="none"/>'
def fig(cost=False):
    title='Which storage rule won?' if cost else 'What does memory add to the current cue?'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 550 350" width="550" height="350" role="img"><title>{title}</title><rect width="550" height="350" fill="#edf3ef" rx="10"/><g font-family="Helvetica,Arial,sans-serif">'+tx(16,30,title,20)
    names=['All decisions','Distant repeats'] if cost else ['All decisions','Repeats','New objects']
    cols=[blue,teal,red]
    for j,name in enumerate(names):
        x=35+170*j
        s+=ln(f'M{x} 54h24',cols[j],6)+tx(x+31,59,name)
    pos=lambda v:303+1950*v if cost else 196+1430*v
    for t in ([-.08,-.04,0,.04,.08] if cost else [-.05,0,.05,.10,.15,.20]):
        s+=ln(f'M{pos(t)} 74V286',ink if t==0 else '#c2d5d1')+tx(pos(t),306,t,14,'middle')
    for i,(key,title) in enumerate(cases.items()):
        y=99+i*54;s+=tx(106,y+6,title,15,'end')
        for j,name in enumerate(names):
            w=['Life','Distant'][j] if cost else ['Life','Repeat','New'][j]
            q=Z[key][w]['pairs']['LiveRecent' if cost else 'LiveLocal']
            v=y+(j-(len(names)-1)/2)*15
            s+=ln(f'M{pos(0)} {v}H{pos(q[0])}',cols[j],11)+ln(f'M{pos(q[1])} {v-4}v8m0 -4H{pos(q[2])}m0 -4v8',ink,1.4)
    return s+tx(275,334,'Regret saved by Live against '+('Recent' if cost else 'Local'),16,'middle')+'</g></svg>'
def interval(a):
    return f'{a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]'
def cols(h,labels,fn):
    return table([h,*cases.values()],[[v,*[fn(k,j) for k in cases]] for j,v in enumerate(labels)])
def tables():
    def comp(h,rows):
        return cols(h,[v[0] for v in rows],lambda k,j:interval(Z[k][rows[j][1]]['pairs'][rows[j][2]]))
    def metrics(w,fields,m):
        return cols(' / '.join(fields),NAMES[:m],lambda k,j:' / '.join(f"{Z[k][w]['means'][f][j]:.3f}" for f in fields))
    primary=comp('Savings vs Local',[(v,w,'LiveLocal') for v,w in [('Life','Life'),('Change · repeats','Repeat'),('Change · visit 3+','Updated'),('Change · new','New')]]+[('Given · repeats','Repeat','GivenLocal')])
    constraints=comp('Live vs comparison',[(m+' · '+w,w,'Live'+m) for m,windows0 in [('Recent',['Life','Distant']),('Clock',['Life','Repeat']),('Foreign',['Life','Repeat']),('Trust',['Life','New']),('Flag',['Life','Repeat','New'])] for w in windows0])
    cont=comp('Savings vs Local',[(m+' · '+w,w,m+'Local') for m,win in [('Live',['EarlyChange','EarlyReturn']),('Old',['Change','Return']),('Recent',['Life','EarlyChange','EarlyReturn','New'])] for w in win])
    rows=[(w,f) for w in ['Near','Distant','Updated'] for f in ['discarded','unread','stale']]
    diag=cols('Live / Recent',[w+' · '+f for w,f in rows],lambda k,j:' / '.join(f'{v:.1%}' for v in X[k]['means'][rows[j][0]][rows[j][1]]))
    details=''
    for w in Z['Motion8']:
        details+='<h3>'+w+'</h3>'+metrics(w,['regret','reward','mse'],9 if w in ('Life','Start') else 10)+metrics(w,['read','overlap'],8)
    count=cols('Decisions per life',list(Z['Motion8']),lambda k,j:f"{Z[k][list(Z[k])[j]]['means']['count']:.1f}")
    cost=cols('Lifetime mean',['Work loss','Squared length'],lambda k,j:f"{Z[k]['Life']['means'][['work','energy'][j]]:.4f}")
    return dict(primary=primary,comparisons=constraints,cont=cont,diag=diag,details=details,count=count,cost=cost)
def examples(s,k,d):
    r=read(s,k,d);a=draw(s,k,d);u,work,y,fc,ww,cw=experience(a)
    intervals0,truth=intervals(r);w=windows(r,k)
    def high(mask,x):return int(np.argmax(np.where(mask,x,-np.inf)))
    reward=r['reward'];diff=reward[:,0]-reward[:,1]
    mid=intervals0[:,0].sum(1)//2;source=np.searchsorted(r['ends'],mid,side='right')
    stale=(source<r['prev'])&(r['ids'][source]==r['ids'][r['cur']])&(r['win'][:,0]>=0)
    picks=[('Distant · Live wins',high(w['Distant'],diff)),('Near · Recent wins',high(w['Repeat']&~w['Distant'],-diff)),
           ('New · false match',high(w['New']&(r['win'][:,0]>=0),reward[:,7]-reward[:,0])),
           ('Outdated memory',high(w['Updated']&stale,reward[:,7]-reward[:,0])),
           ('Visit 3+ · gain',high(w['Updated'],reward[:,0]-reward[:,7])),('First change',2048),
           ('First return',4096),('Before change',1920)]
    assert stale[picks[3][1]]
    grids=[np.r_[0,e] for e in (r['cuts'],np.arange(26,T,26),r['ends'])]
    data=[]
    for label,t in picks:
        b=t//64;now=12*(t+1);opts=a['opts'][t]
        models=[];pred=[]
        for m in range(10):
            j=0 if m==9 else min(m,7);arm=[0,1,2,3,0,0,0,0][j]
            coef=r['rw'][32 if m==9 else b,j].copy() if m!=8 and not (m==9 and b<32) else np.zeros(4)
            win=int(r['win'][t,j])
            rec=intervals0[t,j];l,h=rec
            x=np.zeros(8) if win<0 else a['payload'][l:h,2:].sum(0)/np.sqrt(h-l)
            sim=r['conf'][t,j];gain=coef[1]+coef[2]*sim+coef[3]*sim*sim+(m==6)
            scores=opts@(coef[0]*a['cue'][t]+gain*x)
            pred.append(scores.tolist())
            ids=r['slots'][t,arm];grid=grids[[0,0,1,2][arm]]
            slots=[[int(grid[i-1]),int(grid[i])] for i in ids if i] if j!=7 else []
            models.append(dict(slots=slots,interval=rec.tolist(),gain=float(gain),local=float(coef[0]),content=x.tolist(),sim=float(sim)))
        np.testing.assert_array_equal(np.argmax(pred,axis=1),r['choice'][t])
        np.testing.assert_allclose(np.max(pred,axis=1),r['pred'][t],atol=1e-9)
        c=r['cur'][t];earlier=np.flatnonzero((a['ids']==a['ids'][c])&(np.arange(len(a['ids']))<c))
        history=[[int(grids[2][i]),int(grids[2][i+1])] for i in earlier if grids[2][i+1]>now-104*k-64]
        data.append(dict(t=t,label=label,now=now,capacity=k,visit=int(r['visit'][t]),lag=int(c-r['prev'][t]) if r['prev'][t]>=0 else 0,
            history=history,truth=truth[t].tolist(),models=models,forecast=fc[t].tolist(),cue=a['cue'][t].tolist(),
            moves=u[now-16:now].tolist(),responses=y[now-16:now].tolist(),cmd=opts.tolist(),pred=pred,
            actual=r['pay'][t].tolist(),choice=r['choice'][t].tolist()))
    return data
def payload():
    return dict(cases={name+str(k):[examples(s,k,d) for s in SEEDS] for k in SIZES for d,name in enumerate(DOM)},models=NAMES)
if __name__=='__main__':render(BASE,fig(),payload(),alt=fig(True),**tables())
