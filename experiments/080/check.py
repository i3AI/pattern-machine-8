from diagnose import *
from audit import eq
sample=np.random.default_rng(880).integers(12,size=(20000,12))
count=np.stack([(sample==i).sum(1) for i in range(12)],1)
def verify(x,s):
    eq(s,[x.mean(),*np.quantile(count@x/12,[.025,.975]),(x>0).sum(),np.quantile(x,.5),x.min(),88000+x.argmin()])
def check(s,n,d,i,z,x):
    r=read(s,n,d);y,c,ref,rc=inputs(r,d)
    actions=np.unpackbits(r['bits'],axis=3).astype(bool)
    prior=np.unpackbits(r['context'],axis=1).astype(bool)
    iso=np.unpackbits(r['isolated'],axis=2).astype(bool)
    eq(iso[:,:,:L],actions[:,0,:,:L])
    g=np.stack([y,np.roll(y,-1,axis=1)])
    cost=(actions!=(g[:,None]>=0))*abs(g[:,None])
    match=(iso[:,:,L:]!=(g[:,:,2*L:]>=0))*abs(g[:,:,2*L:])
    t=np.broadcast_to(np.arange(N),y.shape)
    periods=[t<N-1,t<L,(t//L==1),(t//L==2)&(t<N-1),(t//128==32),(t//128==64),(t>=10240)&(t<N-1)]
    extra=[m&(y!=0)&((y>=0)!=b) for m in periods[1:4] for b in (c>=0,prior)]
    for (w,tab),m in zip(z.items(),periods+extra,strict=True):
        assert tab['raw']['count'][i]==m.sum()>0
        cols=len(tab['names'])
        avg=cost[:,:min(11,cols),m].mean(-1)
        if cols==12:avg=np.column_stack((avg,match[:,m[:,2*L:]].mean(-1)))
        eq(avg,tab['raw']['regret'][i])
        assert np.isfinite(tab['raw']['mse'][i]).all()
    rolling=np.concatenate([cost[1,[0,7,5,8,10],:,2*L:-1],match[1,None,:,:-1]])
    eq(np.array([p.mean((1,2)) for p in np.array_split(rolling,64,axis=2)]),x['raw'][i])
    records=json.loads((BASE/'examples'/(path(s,n,d).stem+'.json')).read_text())
    for a in records:
        j=a['pair'];u=a['t']
        eq(a['truth'],g[:,j,u]);eq(a['cue'],c[j,u]);eq(a['gap'],abs(y[j,u]))
        decisions=actions[:,:,j,u]
        if u<L:decisions=decisions[:,:10]
        if u>=2*L:decisions=np.column_stack([decisions,iso[:,j,u-L]])
        assert np.array_equal(decisions,a['actions']) and np.array_equal(decisions,np.asarray(a['estimates'])>=0)
def all_checks():
    Z=json.loads((BASE/'summary.json').read_text());X=json.loads((BASE/'diagnosis.json').read_text())
    for key,(n,d) in cases.items():
        z,x=Z[key],X[key]
        for i,s in enumerate(SEEDS):check(s,n,d,i,z,x)
        for w,tab in z.items():
            for m,a in tab['raw'].items():eq(np.mean(a,0),tab['means'][m])
            a=np.asarray(tab['raw']['regret'])
            for h,l in enumerate(['Now','Next']):
                for key0,b in tab[l].items():
                    i,j=next((i,j) for i,m in enumerate(tab['names']) for j,p in enumerate(tab['names']) if m+p==key0)
                    verify(a[:,h,j]-a[:,h,i],b)
        a=np.asarray(x['raw']);eq(a.mean(0),x['means'])
        for key0,rows in x['pairs'].items():
            i,j=next((i,j) for i,m in enumerate(SELECT) for j,p in enumerate(SELECT) if m+p==key0)
            for b,item in enumerate(rows):verify(a[:,b,j]-a[:,b,i],item)
        v=np.array(z['Life']['raw']['regret'])[:,1];verify(v[:,7]-v[:,5],x['AddLean'])
        print(key, 'verified',flush=True)
if __name__=='__main__':all_checks()
