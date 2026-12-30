from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
cases={name+str(n):f'{name} · {n}' for n in SIZES for name in DOM}
teal,red,blue,ink='#006e6a','#b84425','#536f94','#122e38'
def tx(x,y,t,size=15,anc='start',col=ink):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anc}" fill="{col}">{t}</text>'
def ln(d,c,w=1):
    return f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="none"/>'
def fig(overlap=False):
    title='How much of the interval came back?' if overlap else 'How much did memory help the choice?'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 550 350" width="550" height="350" role="img"><title>{title}</title><rect width="550" height="350" fill="#edf3ef" rx="10"/><g font-family="Helvetica,Arial,sans-serif">'+tx(16,30,title,20)
    names=['Effect','Rolling','Given'];cols=[teal,red,blue]
    for j,name in enumerate(names):
        x=40+153*j
        s+=ln(f'M{x} 54h24',cols[j],6)+tx(x+33,59,name)
    pos=lambda v:116+(490 if overlap else 680)*v
    for v in ([0,.2,.4,.6,.8] if overlap else [0,.1,.2,.3,.4,.5,.6]):
        s+=ln(f'M{pos(v)} 74V286','#c2d5d1')+tx(pos(v),306,v,14,'middle')
    for i,(key,title) in enumerate(cases.items()):
        y=99+i*54;s+=tx(106,y+6,title,15,'end')
        for j,name in enumerate(names):
            q=stat(np.array(Z[key]['Change']['raw']['got'])[:,NAMES.index(name)]) if overlap else Z[key]['Change']['pairs'][name+'Blind']
            v=y+(j-1)*15
            s+=ln(f'M116 {v}H{pos(q[0])}',cols[j],11)+ln(f'M{pos(q[1])} {v-4}v8m0 -4H{pos(q[2])}m0 -4v8',ink,1.4)
    return s+tx(275,334,'Mean overlap on informative requests' if overlap else 'Regret saved per choice against Blind',16,'middle')+'</g></svg>'
def interval(a):
    return f'{a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]'
def cols(h,labels,fn):
    return table([h,*cases.values()],[[v,*[fn(k,j) for k in cases]] for j,v in enumerate(labels)])
def tables():
    def metrics(w,fields,m=7):
        return cols(' / '.join(fields),NAMES[:m],lambda k,j:' / '.join(f"{Z[k][w]['means'][f][j]:.3f}" for f in fields))
    def dif(w):
        return cols('Effect vs',NAMES[1:8],lambda k,j:interval(Z[k][w]['pairs']['Effect'+NAMES[j+1]]))
    rows=[('Given · life','Life','Given'),('Given · change','Change','Given'),('Effect · early change','EarlyChange','Effect'),('Effect · early return','EarlyReturn','Effect'),('Old · change','Change','Old'),('Old · return','Return','Old')]
    tests=cols('Savings vs Blind',[v[0] for v in rows],lambda k,j:interval(Z[k][rows[j][1]]['pairs'][rows[j][2]+'Blind']))
    details=''
    for w in Z['Motion16']:
        details+='<h3>'+w+'</h3>'+metrics(w,['regret','reward','mse'],8 if w in ['Life','Start'] else 9)
        if w!='Independent':details+=metrics(w,['candidates','best','got'])
    return dict(changed=dif('Change'),life=dif('Life'),tests=tests,details=details,paths=metrics('Change',['candidates','best','got']))
def examples(s,n,d):
    r=read(s,n,d);a=draw(s,n);T=n*20;ix=np.arange(512,1024)
    good=r['useful'][ix];best,got=overlaps(r)
    delta=r['reward'][ix,0]-r['reward'][ix,4]
    def argmax(x):return int(ix[np.argmax(np.where(good,x,-np.inf))])
    picks=[('First change',512),('Effect ahead',argmax(delta)),('Rolling ahead',argmax(-delta)),('Partial recall',argmax(np.where((got[ix,0]>.15)&(got[ix,0]<.65),r['reward'][ix,0]-r['reward'][ix,7],-np.inf))),
           ('Lost in storage',argmax(best[ix,5]-best[ix,0])),('Initial scan',0),('First return',1024)]
    rows=[]
    for label,t in picks:
        b=t//B;u0=t%B;q=block(s,n,d,b,a)
        u,work,y,req=move(q,r['ww'][b],a['W'])
        u=u[u0];y=y[u0];req=req[u0]
        z=statistics(u[None,:T],y[None]);eg,sg=gains(z,y[None])
        cuts=np.arange(12,T-11,4)
        mask=np.unpackbits(r['mask'][t],axis=1)[:,:len(cuts)]
        np.testing.assert_array_equal(mask,np.vstack([peaks(eg),peaks(sg)]))
        earlier=cuts[np.unpackbits(r['mask'][t-1,0])[:len(cuts)]>0] if t else np.arange(20,T,20)
        grids=[cuts[mask[0]>0],cuts[mask[1]>0],earlier,np.arange(20,T,20),np.arange(20,T,4),q['end'][u0,:-1],cuts[mask[0]>0],[],cuts[mask[0]>0]]
        left=r['left'][t];right=r['right'][t];sums=prefix(q['payload'][u0:u0+1])[0]
        sim=match(z,address(u[None,T:],req[None]),left[None],right[None])[0]
        np.testing.assert_allclose(sim,r['sim'][t],atol=1e-7)
        agg=sums[right]-sums[left];tag=unit(agg[...,:2])
        x=agg[...,2:]/np.sqrt((right-left).astype(float))[...,None]
        design=np.concatenate([np.ones((*tag.shape[:2],1)),(tag[...,None]*r['forecast'][t]).reshape(*tag.shape[:2],4)],-1)
        predictions=[];models=[];opts=q['opts'][u0]
        for m in range(9):
            i=m if m<7 else 0;win=int(r['win'][t,i]) if m!=7 else -1
            val=x[i,win] if win>=0 else np.zeros(8)
            coef=r['rw'][8 if m==8 else b,i]
            gain=float(design[i,win]@coef) if win>=0 and (m!=8 or b>=8) else 0.
            predictions.append((opts@val*gain).tolist())
            slots=np.column_stack([left[i],right[i]]).tolist() if m!=7 else []
            models.append(dict(cuts=list(map(int,grids[m])),slots=slots,win=win,sim=sim[i].tolist() if slots else [],
                               value=val.tolist(),gain=gain))
        np.testing.assert_array_equal(np.argmax(predictions,axis=1),r['choice'][t])
        np.testing.assert_allclose(np.max(predictions,axis=1),r['pred'][t],atol=1e-9)
        rows.append(dict(t=int(t),label=label,truth=r['truth'][t].tolist(),useful=bool(r['useful'][t]),
            cmd=opts.tolist(),pred=predictions,choice=r['choice'][t].tolist(),actual=r['pay'][t].tolist(),models=models,
            curve=eg[0].tolist(),sight=sg[0].tolist(),forecast=r['forecast'][t].tolist(),
            moves=u[T:].tolist(),responses=req.tolist(),sensor=y[:,0].tolist(),length=T))
    return rows
def payload():
    return dict(cases={name+str(n):[examples(s,n,d) for s in SEEDS] for n in SIZES for d,name in enumerate(DOM)},models=NAMES)
if __name__=='__main__':render(BASE,fig(),payload(),alt=fig(True),**tables())
