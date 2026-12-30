"""Independent counts, intervention arithmetic, probe estimates and paired intervals."""
from score import *
def eq(x,y):np.testing.assert_allclose(x,y,atol=1.e-9,rtol=0)
def check_job(s,k,d):
    r=read(s,k,d);ticks=np.arange(N)
    with np.load(BASE/'probes'/path(s,k,d).name) as v:q,u,bid=v['q'],v['history'],v['bid']
    a=old.world(s,k,d);truth,x,y,e,j=sensing(s,k,a,r)
    replay=simulate(q,a['cue'],r['mem'],r['sim'],a['opts'],y,x[0],truth[0],e,j)
    port=r['port'][0,0];pick=r['choice'][0,0]
    obs=(x[0,ticks,port]*a['opts'][ticks,pick]).sum(-1)
    eq(obs,u[0]);eq(replay['pred'],r['pred'][0])
    # Independently calculate the target of the port-specific fit without its contribution.
    w=replay['weights'][ticks//64];o=a['opts'][ticks,pick]
    score=w[:,0]*(a['cue']*o).sum(-1)+(r['mem']*o).sum(-1)*(w[:,1]+w[:,2]*r['sim']+w[:,3]*r['sim']**2)
    score+=w[:,4]*np.einsum('bi,bij,bj->b',q,w[:,36:324].reshape(N,36,8),o)
    eq(y[ticks,pick]-score,u[1])
    family=r['family'];tr=truth[0]
    mat=np.eye(36);cross=np.zeros((36,4))
    S=np.zeros((4,36,36));C=np.zeros((4,36))
    for t in range(0,N,B):
        sl=slice(t,t+B);wt=.98**((t-1-ticks[:t])//64)
        eq(q[sl]@np.linalg.solve(mat,cross),bid[2,sl])
        eq(bid[3,sl],np.tile(wt@tr[:t]/(1+wt.sum()),(64,1)))
        for c in range(4):
            ok=(port[:t]==c)
            def group(v):return np.bincount(family[:t],weights=v*wt*ok,minlength=k*3//4)[family[sl]]
            eq(group(u[0,:t]*u[1,:t])/(1+group(u[0,:t]**2)),bid[1,sl,c])
            eq(q[sl]@np.linalg.solve(S[c]+np.eye(36),C[c]),bid[0,sl,c])
            m=(port[sl]==c);v=q[sl][m]*obs[sl][m,None]
            S[c]=.98*S[c]+v.T@v;C[c]=.98*C[c]+v.T@u[1,sl][m]
        mat=.98*mat+.02*np.eye(36)+q[sl].T@q[sl];cross=.98*cross+q[sl].T@tr[sl]
    used=np.where(e,j,np.argmax(np.abs(bid),2))
    signed=tr[ticks,used]*np.sign(bid[np.arange(4)[:,None],ticks,used])
    hits=abs(tr[ticks,used])>.5
    peak=y.max(1)
    reward=y[ticks,r['choice']]
    err=(reward-r['pred'])**2
    def merge(x):
        return np.concatenate([x[:,:9],(x[:,10:14].sum(1)/4)[:,None],x[:,9:10]],1)
    best=abs(truth).argmax(2)
    pos=(ticks+1)*12;idx=np.searchsorted(r['ends'],pos)
    seen=r['visit'];first=(seen==1)&np.isin(ticks,np.unique(idx,return_index=True)[1])
    recent=pos-np.r_[0,r['ends']][idx]
    change=np.arange(2048,4096)
    def which(cond):return change[cond[change]]
    rows={};probe={}
    for name,ls in dict(Life=ticks,Change=change,Start=ticks[:2048],Return=ticks[4096:],
       EarlyChange=change[:128],EarlyReturn=ticks[4096:4224],First=which(first),AllFirst=ticks[first],
       Short=which(first&(recent<7)),Long=which(first&(recent>=7)),Updated=which(seen>2)).items():
        rows[name]=dict(count=len(ls),payoff=merge(reward)[:,:,ls].mean(-1),regret=merge(peak-reward)[:,:,ls].mean(-1),
           mse=merge(err)[:,:,ls].mean(-1),work=r['work'][ls].mean(),energy=r['energy'][ls].mean(),
           hit=(r['port'][:,:,ls]==best[:,None,ls]).mean(-1))
        probe[name]=np.stack([hits[:,ls].mean(1),(signed[:,ls]>0).mean(1),np.square(bid[:,ls]-tr[ls]).mean((1,2))])
    return rows,probe
def total():
    Z,D=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
    idx=np.random.default_rng(884).choice(12,(20000,12))
    def check(v,stats):
        eq([v.mean(),*np.quantile(v[idx].mean(1),[.025,.975]),sum(v>0),np.median(v),v.min(),88400+v.argmin()],stats)
    for name,(k,d) in cases.items():
        jobs=[json.loads((BASE/'scores'/f'{s}-{k}-{d}.json').read_text()) for s in SEEDS]
        for w,z in Z[name].items():
            for m,t in z['raw'].items():
                raw=np.stack([a[0][w][m] for a in jobs]);eq(raw,t);eq(raw.mean(0),z['means'][m])
            v=np.array(z['raw']['regret'])
            for cond,rows in zip(('Linked','Private','Difference'),(v[:,0],v[:,1],v[:,0]-v[:,1])):
                for key,stats in z[cond].items():
                    i,j=(NAMES.index(key[:-4]),3) if key.endswith('Bare') and key!='Bare' else (0,NAMES.index(key))
                    check(rows[:,j]-rows[:,i],stats)
        for w,z in D[name].items():
            u=np.stack([a[1][w] for a in jobs]);eq(u,z['raw']);eq(u.mean(0),z['means'])
            for key,i,j in [('family',1,0),('labels',2,0),('context',2,3)]:
                for a,stats in zip((u[:,:,i]-u[:,:,j]).T,z['contrasts'][key]):check(a,stats)
        print('verified',name)
if __name__=='__main__':
    if len(sys.argv)>1:
        args=job(int(sys.argv[1]));a=check_job(*args)
        (BASE/'scores'/path(*args).with_suffix('.json').name).write_text(json.dumps(a,default=lambda x:x.tolist(),allow_nan=False))
    else:total()
