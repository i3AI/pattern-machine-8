"""Independent fixed-history action effects and score verification for both paths."""
from audit import eq,validate
from score import *
def zero_check(s,k,d,r):
    with np.load(BASE/'zero'/path(s,k,d).name) as f:z=dict(f)
    a,q,l,_,desc=prepare(s,k,d)
    _,readings,y,_,_=sensing(s,k,a,l)
    x=z['level'];t=np.arange(N);pick=z['choice'];actual=y[t,pick];signed=actual*r['ctx']
    for key in ['choice','port','horizon']:eq(z[key][:3072],r[key][0,:3072])
    eq(x[:3073],r['level'][0,:3073])
    totals=np.bincount(t+r['delay'],signed,minlength=N+1)[1:N+1]
    eq(x[1:],np.where(r['tone'],1.8*np.tanh((.92*x[:-1]+.34*totals)/1.8),.84*x[:-1]+.3*totals)+.08*r['noise'])
    fast=np.zeros((7,7));high=np.zeros((289,289));sensors=np.zeros((4,37,37))
    past=np.column_stack([np.ones(N),x[:-1]]+[np.r_[np.zeros(i),signed[:-i]] for i in range(1,8)]+[signed])
    history=np.zeros((10,18));i=np.arange(B);pending=None
    for b,row in enumerate(z['fast']):
        u=B*b;sl=slice(u,u+B);g=z['slow'][b]
        f,h,p=np.split(row,[6,294]);p=p.reshape(4,36)
        for mat,w in [(fast,f),(high,h),(sensors,p)]:validate(mat,w)
        if u:
            jj=np.arange(max(0,u-7-B),u-7)
            history=.8*history+past[jj].T@np.column_stack([past[jj],x[jj[:,None]+np.arange(1,9)]])
        eq((history[:,:10]+np.eye(10))@g[:10],history[:,10:],1.e-7);eq(g[10:],0)
        opt=a['opts'][sl];code=desc[0][1,sl];ports=code@p.T
        sel=np.where(r['explore'][sl],r['draw'][sl],abs(ports).argmax(1))
        eq(sel,z['port'][sl])
        dot=lambda v:(opt@v[...,None])[...,0]
        xm=dot(r['mem'][sl]);sensor=dot(readings[0,sl][i,sel])
        terms=np.stack([dot(a['cue'][sl]),xm,xm*r['sim'][sl,None],xm*r['sim'][sl,None]**2,
              dot(code@h.reshape(36,8)),sensor*ports[i,sel,None]],2)
        pred=terms@f;eq(pred,z['pred'][sl])
        level=(past[sl,:9]@g[:9])[:,None]+(pred*r['ctx'][sl,None])[:,:,None]*g[9]
        hz=z['horizon'][sl].astype(int)-1
        var=level.var(1);eq(var.max(1),var[i,hz])
        full=level[i,:,hz];eq(full,z['future'][sl])
        j=pick[sl];eq((pred-(2*full**2 if u<END else 0)).argmax(1),j)
        def learn(mat,A,Y):
            w=np.column_stack([A,Y]);mat+=w.T@w
        fast*=.8;high*=.98;sensors*=.98
        learn(fast,terms[i,j],actual[sl])
        if pending is not None:
            v,action,y0,port,reading,res=pending
            learn(high,(v[:,:,None]*action[:,None]).reshape(64,288),y0)
            for c in range(4):
                m=port==c
                learn(sensors[c],v[m]*reading[m,None],res[m])
        pending=(desc[1][1,sl],opt[i,j],actual[sl],sel,sensor[i,j],actual[sl]-terms[i,j,:5]@f[:5])
    obs=np.stack([r['level'][0,:-1],x[:-1]])
    reward=np.stack([y[t,r['choice'][0]],actual])
    score=np.square(obs-r['goal'])
    val=np.stack([reward-2*score,reward,score,obs*np.sign(r['goal'])])
    return {w:val[:,:,a].mean(-1) for w,a in dict(Novel=t[3072:5120],First=t[3072:3200],LateLong=t[3072:3584],
        LateShort=t[4608:5120],Opening=t[3072:5120].reshape(64,32)[:,:7].ravel(),Settled=t[3072:5120].reshape(64,32)[:,7:].ravel()).items()}
def evaluate(s,k,d):
    r=read(s,k,d);t=np.arange(N);j=r['choice'];y=r['reward'];x=r['level'];hz=r['horizon']
    paid=np.take_along_axis(y.T,j,axis=0)
    delta=(paid-np.take_along_axis(y.T,(j+1)%8,axis=0))*r['ctx']
    # Change only the original action. Use each factual next reading to recover the other contributions.
    gap=np.zeros_like(paid);obs=np.zeros_like(paid)
    for dt in range(1,9):
        count=N+1-dt
        after=x[:,dt:];tone=r['tone'][dt-1:]
        z=gap[:,:count]
        change=delta[:,:count]*(r['delay'][:count]==dt)
        diff=.84*z+.30*change
        if tone.any():
            raw=after[:,tone]-.08*r['noise'][dt-1:][tone]
            prev=np.arctanh(raw/1.8)-(.92*z[:,tone]+.34*change[:,tone])/1.8
            diff[:,tone]=raw-1.8*np.tanh(prev)
        gap[:,:count]=np.where(hz[:,:count]>=dt,diff,z)
        obs[:,:count]=np.where(hz[:,:count]==dt,after,obs[:,:count])
    mature=hz+t<=N
    val=measures(r)
    eq(val['gap'][mature],gap[mature])
    win=dict(Active=t[:5120],Familiar=t[:3072],Novel=t[3072:5120],First=t[3072:3200],Long=t[2048:3584],
        LateLong=t[3072:3584],LateShort=t[4608:5120],Slower=t[1536:1664],Faster=t[3584:3712],Release=t[-1024:],
        EarlyRelease=t[5120:5248],Updated=t[-1024:][r['visit'][-1024:]>2])
    diff=(x[:,:-1]-r['goal'])**2;out={}
    for w,idx in win.items():
        mask=mature[:,idx]
        mm=lambda z:np.stack([v[m].mean() for m,v in zip(mask,z[:,idx])])
        out[w]=dict(count=len(idx),mature=mask.sum(1),work=r['work'][idx].mean(),energy=r['energy'][idx].mean(),
            utility=(paid[:,idx]-2*diff[:,idx]*(idx<5120)).mean(1),payoff=paid[:,idx].mean(1),deviation=diff[:,idx].mean(1),
            regret=(y[idx].max(1)-paid[:,idx]).mean(1),forecast=mm((obs-r['future'][:,:,0])**2),
            gapPower=mm(gap**2),gapError=mm((gap+np.diff(r['future'],axis=-1)[:,:,0])**2),
            exact=(hz[:,idx]==r['delay'][idx]).mean(1),before=(hz[:,idx]<r['delay'][idx]).mean(1),
            portHit=(r['truth'][0,idx,r['port'][:,idx]]!=0).mean(1))
        if idx.min()>=5120:
            out[w]['mute']=paid[0,idx].mean()-y[idx,r['muted'][idx]].mean()
            out[w]['uniform']=paid[0,idx].mean()-y[idx[:,None],r['forced'][idx]].mean()
    return out,zero_check(s,k,d,r)
def check():
    Z,D=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
    draws=np.random.default_rng(886).choice(12,(20000,12))
    def verify(v,target):
        eq([v.mean(),*np.quantile(v[draws].mean(1),[.025,.975]),sum(v>0),np.median(v),v.min(),88600+v.argmin()],target)
    for k0,(k,d) in cases.items():
        data=[json.loads((BASE/'scores'/path(s,k,d).with_suffix('.json').name).read_text()) for s in SEEDS]
        for w,z in Z[k0].items():
            for field,ref in z['raw'].items():
                a=np.stack([x[0][w][field] for x in data])
                eq(a,ref);eq(a.mean(0),z['means'][field])
            for key in ('utility','payoff','deviation'):
                v=np.array(z['raw'][key])
                for i,j in pairs:verify((v[:,i]-v[:,j])*(-1 if key=='deviation' else 1),z[key][NAMES[i]+NAMES[j]])
            for name,v in zip(NAMES,(np.array(z['raw']['gapPower'])-z['raw']['gapError']).T):verify(v,z['gap'][name])
            for key in ('mute','uniform'):
                if key in z:verify(np.array(z['raw'][key]),z[key])
        for w,z in D[k0].items():
            v=np.stack([x[1][w] for x in data]);eq(v,z['raw']);eq(v.mean(0),z['means'])
            for j,key in enumerate(['utility','payoff','deviation','tracking']):verify((v[:,j,0]-v[:,j,1])*(-1 if j==2 else 1),z[key])
        print('verified',k0,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:
        args=job(int(sys.argv[1]))
        (BASE/'scores'/path(*args).with_suffix('.json').name).write_text(json.dumps(evaluate(*args),default=lambda x:x.tolist(),allow_nan=False))
    else:check()
