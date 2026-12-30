from run import *
cases={m+str(k):(k,d) for k in [8,32] for d,m in enumerate(['Motion','Tone'])}
P=np.eye(12)[np.random.default_rng(887).integers(12,size=(20000,12))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(P@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),int(SEEDS[x.argmin()])]
def masks(r):
    t=np.arange(N)
    out={w:(t>=a)&(t<b) for w,a,b in [
        ('Active',0,5120),('Familiar',0,3072),('Novel',3072,5120),('Switch',2304,4352),('Return',4352,5120),
        ('EarlyB',2304,2432),('LateB',2432,2816),('EarlyA',4352,4480),('LateA',4480,4864),
        ('Start',0,128),('First',3072,3200),('Release',5120,6144),('EarlyRelease',5120,5248)]}
    out['Both']=out['EarlyA']|out['LateA']|out['EarlyB']|out['LateB']
    out['Updated']=out['Release']&(r['visit']>=3)
    return out
def measures(r):
    t=np.arange(N);j=r['choice'];paid=r['reward'][t,j]
    need=np.r_[r['need'],0]
    x=r['state'][:,np.arange(N+1),need]
    dev=(x[:,:N]-r['goal'])**2
    hz=t+r['horizon'];actual=x[np.arange(M)[:,None],hz.clip(max=N)]
    v=r['projection']
    cos=(v*r['mix'][need[:N:B]]).sum(-1)/np.maximum(1e-15,np.linalg.norm(v,axis=-1))
    return dict(utility=paid-2*dev*(t<END),payoff=paid,deviation=dev,regret=r['reward'].max(1)-paid,
        align=cos.repeat(B,1),level=(x[:,:N]-r['issued'])**2,hit=r['horizon']==r['delay'],
        forecast=(actual-r['future'])**2,mature=hz<=N,changed=j!=j[6],port=r['port']==abs(r['truth'][0]).argmax(1),
        mute=paid[0]-r['reward'][t,r['muted']],uniform=paid[0]-r['reward'][t[:,None],r['forced']].mean(1))
def row(s,k,d):
    r=read(s,k,d);v=measures(r)
    out={}
    for w,mask in masks(r).items():
        assert mask.any()
        m=v['mature']&mask
        a=dict(count=int(mask.sum()),work=r['work'][mask].mean(),energy=r['energy'][mask].mean(),mature=m.sum(1))
        for key,z in v.items():
            if key=='mature' or (key in ('uniform','mute') and w not in ('Release','Updated','EarlyRelease')):continue
            a[key]=np.mean(z,axis=-1,where=m if key=='forecast' else mask)
        out[w]=a
    return out
pairs=[(i,j) for i in range(M) for j in range(M) if i!=j and (i==0 or j==6)]
def summarize(k,d):
    rows=[row(s,k,d) for s in SEEDS];out={}
    for w in rows[0]:
        raw={x:np.stack([a[w][x] for a in rows]) for x in rows[0][w]}
        cmp={}
        for key,sign in [('utility',1),('payoff',1),('deviation',-1)]:
            v=raw[key]*sign
            cmp[key]={NAMES[i]+NAMES[j]:stat(v[:,i]-v[:,j]) for i,j in pairs}
        cmp['align']={name:stat(raw['align'][:,i]) for i,name in enumerate(NAMES)}
        for tag in ('mute','uniform'):
            if tag in raw:cmp[tag]=stat(raw[tag])
        out[w]=dict(raw={x:y.tolist() for x,y in raw.items()},means={x:y.mean(0).tolist() for x,y in raw.items()},**cmp)
    return out
def tests(z):
    checks={}
    for w in ('Active','Novel'):
        for name in ['GivenGreedy','RecodeGreedy','RecodeMispaired','RecodePredict','RecodeEffect','RecodeWide']:
            checks[w+name]=z[w]['utility'][name][1]>0
        checks[w+'error']=z[w]['deviation']['RecodeGreedy'][1]>0
        checks[w+'direction']=z[w]['align']['Recode'][1]>0
    for w in ('Switch','Return','LateB','LateA'):checks[w]=z[w]['utility']['RecodeGreedy'][1]>0
    for w in ('Active','Both'):checks[w+'Carry']=z[w]['utility']['RecodeCarry'][1]>0
    for w in ('Release','EarlyRelease'):checks[w]=z[w]['payoff']['RecodeGreedy'][1]>-.05
    checks['memory']=z['Updated']['mute'][1]>0;checks['sensor']=z['Release']['uniform'][1]>0
    return checks
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==48
    Z={key:summarize(*args) for key,args in cases.items()}
    (BASE/'summary.json').write_text(json.dumps(Z,allow_nan=False))
    for key,z in Z.items():
        print(key,'failed',[n for n,x in tests(z).items() if not x])
        for w in ['Active','Novel','LateB','LateA','Release']:
            print(w,np.round(z[w]['means']['utility'],3),np.round(z[w]['means']['align'][0],3))
