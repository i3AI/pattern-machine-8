from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
cases={name+str(n):f'{name} · {n}' for n in SIZES for name in DOM}
teal,red,blue,ink='#006e6a','#b84425','#536f94','#122e38'
def tx(x,y,t,size=15,anc='start',col=ink):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anc}" fill="{col}">{t}</text>'
def ln(d,c,w=1):
    return f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="none"/>'
def fig(price=False):
    title='Savings after charging for movement' if price else 'Recognition during repetitive work'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 550 348" width="550" height="348" role="img"><title>{title}</title><rect width="550" height="348" fill="#edf3ef" rx="10"/><g font-family="Helvetica,Arial,sans-serif">'+tx(16,30,title,20)
    names=['Spare','Switch'] if price else ['Work','Spare','Switch']
    for j,name in enumerate(names):
        x=40+153*j
        s+=ln(f'M{x} 54h24',dict(Work=blue,Spare=teal,Switch=red)[name],6)+tx(x+33,59,name)
    pos=lambda v:272+1220*v if price else 112+6.7*v
    for t in ([-.1,0,.1,.2] if price else [0,15,30,45,60]):
        s+=ln(f'M{pos(t)} 74V286',ink if t==0 else '#c2d5d1')+tx(pos(t),306,t,14,'middle')
    for i,(key,title) in enumerate(cases.items()):
        y=98+i*54;s+=tx(102,y+6,title,15,'end')
        for j,name in enumerate(names):
            col=dict(Work=blue,Spare=teal,Switch=red)[name]
            q=Z[key]['Life']['pairs']['priced'+name+'Work'] if price else stats(np.array(Z[key]['ChangeRepeated']['raw']['hit'])[:,NAMES.index(name)])
            v=y+(j-(len(names)-1)/2)*15
            s+=ln(f'M{pos(0)} {v}H{pos(q[0])}',col,11)+ln(f'M{pos(q[1])} {v-4}v8m0 -4H{pos(q[2])}m0 -4v8',ink,1.4)
    return s+tx(275,334,'Lifetime loss avoided vs Work per scan' if price else 'Correct retrieval per informative request (%)',16,'middle')+'</g></svg>'
def interval(a):
    return f'{a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]'
def cols(h,labels,fn):
    return table([h,*cases.values()],[[v,*[fn(k,j) for k in cases]] for j,v in enumerate(labels)])
def tables():
    def metrics(window,fields,n=4,precision=3):
        return cols(' / '.join(fields),NAMES[:n],lambda k,j:' / '.join(f"{Z[k][window]['means'][f][j]:.{precision}f}" for f in fields))
    def comp(label,pairs):
        return cols(label,[l for l,w,p in pairs],lambda k,j:interval(Z[k][pairs[j][1]]['pairs'][pairs[j][2]]))
    price=comp('Savings vs Work',[('Spare · no price','Life','lossSpareWork'),('Switch · no price','Life','lossSwitchWork'),('Spare · priced','Life','pricedSpareWork'),('Switch · priced','Life','pricedSwitchWork'),('Switch vs Spare · priced','Life','pricedSwitchSpare')])
    details=comp('Paired savings',[(m+' vs Blind · '+w,w,'regret'+m+'Blind') for m,windows0 in [('Known',['Life','Change']),('Switch',['EarlyChange','EarlyReturn']),('Old',['Change','Return'])] for w in windows0]+[('Spare vs Random · '+w,w,'regretSpareRandom') for w in ['Life','Change']]+[(m+' vs '+b+' · '+w,w,'loss'+m+b) for m,rivals,win in [('Spare',['Work','Noise','Foreign'],['Life','ChangeRepeated']),('Switch',['Work','Noise'],['Life','Change'])] for w in win for b in rivals]+[('Switch vs Noise · priced','Life','pricedSwitchNoise')])
    for w in ['Start','Change','Return','Life','Repeated','Varying','ChangeRepeated','ChangeVarying']:
        details+='<h3>'+w+'</h3>'+metrics(w,['regret','mse'],9 if w in ('Change','Return','ChangeRepeated','ChangeVarying') else 8)+metrics(w,['hit','wrong'],7,1)
    return dict(price=price,work=metrics('Life',['work','energy'],4,5),
      blind=comp('Regret saved vs Blind',[(m+' · '+w,'Change'+w,'regret'+m+'Blind') for w in ['Repeated','Varying'] for m in NAMES[:4]]),
      limits=cols('Break-even × 10⁴',['Spare','Switch'],lambda k,j:interval(np.array(Z[k]['Life']['pairs'][['priceSpare','priceSwitch'][j]])*1e4)),
      details=details)
def examples(s,n,d):
    r=read(s,n,d);a=draw(s,n,d);payoff=pay(a)
    ix=np.arange(1024,2048);rep=a['repeat'][ix];ok=a['signal'][ix]
    diff=r['reward'][ix,1]-r['reward'][ix,0]
    picks=[('First change',1024),('Repeated · biggest gain',ix[np.argmax(np.where(rep&ok,diff,-np.inf))]),
           ('Repeated · biggest loss',ix[np.argmin(np.where(rep,diff,np.inf))]),
           ('Varying · Work succeeds',ix[np.argmax(np.where(~rep&ok,r['reward'][ix,0]-r['reward'][ix,7],-np.inf))]),
           ('Initial work',0),('First return',2048)]
    samples=[]
    for label,t in picks:
        b=t//64;true=a['requested'][t];cmd=a['commands'][t]
        blockdata=block(s,n,d,b,a)
        q={k:(x[t%64:t%64+1] if isinstance(x,np.ndarray) else x) for k,x in blockdata.items()}
        traces=[]
        for j in range(4):
            ww=r['ww'][b,j]
            u,y,obs,sim,other,bad=contact(q,ww,NAMES[j],a['W'])
            np.testing.assert_allclose(sim[0],r['sim'][t,j],atol=1e-7)
            if j==1:
                foreign=other[0].tolist()
                np.testing.assert_allclose(bad[0],r['sim'][t,4],atol=1e-7)
            yh=(u*(q['v']@ww)).sum(-1)
            traces.append([dict(job=q['v'][0,i].tolist(),u=u[0,i].tolist(),y=y[0,i].tolist(),hat=yh[0,i].tolist(),sense=obs[0,i].tolist()) for i in [true,-1]])
        keep=[(np.flatnonzero(v)+1).tolist() for v in r['keep'][t]]
        keep+=[[],keep[3]]
        win=r['win'][t].astype(int).tolist()+[-1,int(r['win'][t,3])]
        design=features(a['tag'][t:t+1],r['forecast'][t:t+1])[0]
        def calc(j,beta):
            return cmd@a['x'][t,j]*(design[j]@beta) if j>=0 else np.zeros(8)
        values=[calc(win[i],r['rw'][b,i]) for i in range(7)]+[np.zeros(8),calc(win[3],r['rw'][16,3]) if b>=16 else np.zeros(8)]
        choices=r['choice'][t].tolist()
        np.testing.assert_allclose(np.max(values,axis=1),r['pred'][t],atol=1e-9)
        np.testing.assert_array_equal(np.argmax(values,axis=1),choices)
        sims=[r['sim'][t,j].astype(float).tolist() if j>=0 else [] for j in [0,1,2,3,4,1,-1,-1,3]]
        samples.append(dict(label=label,t=int(t),truth=int(true+1),useful=bool(a['signal'][t]),rep=bool(a['repeat'][t]),kept=keep,win=[v+1 for v in win],sim=sims,
                 choice=choices,pred=np.array(values).tolist(),actual=payoff[t].tolist(),cmd=cmd.tolist(),content=a['x'][t].tolist(),forecast=r['forecast'][t].tolist(),
                 traces=traces,foreign=foreign,work=r['work'][t].tolist(),energy=r['energy'][t].tolist()))
    return samples
def payload():
    data={}
    for n in SIZES:
        for d,name in enumerate(DOM):data[name+str(n)]=[examples(s,n,d) for s in SEEDS]
    cost={k:[Z[k]['Life']['raw'][f] for f in ['loss','energy']] for k in cases}
    return dict(cases=data,models=NAMES,route=ROUTE,cost=cost)
if __name__=='__main__':render(BASE,fig(),payload(),alt=fig(True),**tables())
