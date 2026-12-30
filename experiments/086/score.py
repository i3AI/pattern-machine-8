from run import *
cases={m+str(k):(k,d) for k in [8,32] for d,m in enumerate(['Motion','Tone'])}
P=np.eye(12)[np.random.default_rng(886).integers(12,size=(20000,12))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(P@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),int(SEEDS[x.argmin()])]
def masks(r):
    t=np.arange(N)
    win=dict(Active=(0,5120),Familiar=(0,3072),Novel=(3072,5120),First=(3072,3200),
        Long=(2048,3584),LateLong=(3072,3584),LateShort=(4608,5120),
        Slower=(1536,1664),Faster=(3584,3712),Release=(5120,N),EarlyRelease=(5120,5248))
    u={w:(t>=a)&(t<b) for w,(a,b) in win.items()}
    u['Updated']=u['Release']&(r['visit']>=3)
    return u
def measures(r):
    t=np.arange(N);target=t+r['horizon']
    valid=target<=N
    j=r['choice'];y=r['reward'];gain=y[t,j]
    x=r['level'];chosen=x[np.arange(M)[:,None],target.clip(max=N)]
    dose=gain*r['ctx']
    arrival=np.zeros((M,N+8))
    np.add.at(arrival,(np.arange(M)[:,None],t+r['delay']),dose)
    delta=(y[t,(j+1)%8]-gain)*r['ctx']
    # Perturb only the receipt due to this choice. Follow the factual future otherwise.
    alt=x[:,:-1].copy();result=np.zeros_like(alt)
    for dt in range(1,9):
        step=(t+dt-1).clip(max=N-1)
        add=arrival[:,t+dt]+delta*(r['delay']==dt)
        alt=np.where(r['tone'][step],1.8*np.tanh((.92*alt+.34*add)/1.8),.84*alt+.30*add)+.08*r['noise'][step]
        result=np.where(r['horizon']==dt,alt,result)
    gap=chosen-result;fgap=r['future'][:,:,0]-r['future'][:,:,1]
    err=(x[:,:-1]-r['goal'])**2
    plain=gain-2*err*(t<END)
    return dict(utility=plain,payoff=gain,deviation=err,regret=y.max(1)-gain,exact=r['horizon']==r['delay'],
        before=r['horizon']<r['delay'],forecast=(chosen-r['future'][:,:,0])**2,gap=gap,
        gapPower=gap**2,gapError=(gap-fgap)**2,valid=valid,receipt=dose,
        mute=gain[0]-y[t,r['muted']],uniform=gain[0]-y[t[:,None],r['forced']].mean(1),
        portHit=r['port']==abs(r['truth'][0]).argmax(1))
def row(s,k,d):
    r=read(s,k,d);v=measures(r);doc={}
    for w,m in masks(r).items():
        assert m.any()
        u=dict(count=int(m.sum()),work=r['work'][m].mean(),energy=r['energy'][m].mean(),mature=(v['valid']&m).sum(1))
        for key in ('utility','payoff','deviation','regret','exact','before','portHit'):
            u[key]=v[key][:,m].mean(-1)
        for key in ('forecast','gapPower','gapError'):
            u[key]=np.mean(v[key],axis=1,where=v['valid']&m)
        if w in ('Updated','Release','EarlyRelease'):
            for key in ('mute','uniform'):u[key]=v[key][m].mean()
        doc[w]=u
    return doc
pairs=[(i,j) for i in range(M) for j in range(M) if i!=j and (i==0 or j==6)]
def summarize(k,d):
    rows=[row(s,k,d) for s in SEEDS];out={}
    for w in rows[0]:
        raw={x:np.stack([a[w][x] for a in rows]) for x in rows[0][w]}
        cmp={}
        for key,sign in [('utility',1),('payoff',1),('deviation',-1)]:
            v=raw[key]*sign
            cmp[key]={NAMES[i]+NAMES[j]:stat(v[:,i]-v[:,j]) for i,j in pairs}
        cmp['gap']={name:stat((raw['gapPower']-raw['gapError'])[:,i]) for i,name in enumerate(NAMES)}
        for tag in ('mute','uniform'):
            if tag in raw:cmp[tag]=stat(raw[tag])
        out[w]=dict(raw={x:y.tolist() for x,y in raw.items()},means={x:y.mean(0).tolist() for x,y in raw.items()},**cmp)
    return out
def tests(z):
    checks={}
    for w in ('Active','Novel'):
        for i,j in pairs:
            label=NAMES[i]+NAMES[j];checks[w+label]=z[w]['utility'][label][1]>0
    for w in ('LateLong','LateShort'):checks[w]=z[w]['utility']['ReturnGreedy'][1]>0
    for name in NAMES:
        if name=='Greedy':continue
        checks[name+'Need']=z['Novel']['deviation'][name+'Greedy'][1]>0
        checks[name+'Gap']=z['Active']['gap'][name][1]>0
        for w in ('Release','EarlyRelease'):checks[name+w]=z[w]['payoff'][name+'Greedy'][1]>-.05
    checks['memory']=z['Updated']['mute'][1]>0;checks['sensor']=z['Release']['uniform'][1]>0
    return checks
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==48
    Z={key:summarize(*args) for key,args in cases.items()}
    (BASE/'summary.json').write_text(json.dumps(Z,allow_nan=False))
    for key,z in Z.items():
        print(key,'failed',[n for n,x in tests(z).items() if not x])
        for w in ['Active','Novel','First','LateLong','LateShort','Release']:
            print(w,np.round(z[w]['means']['utility'],4))
        for field in ['payoff','deviation','exact','before','gapPower','gapError']:
            print(field,np.round(z['Active']['means'][field],4))
