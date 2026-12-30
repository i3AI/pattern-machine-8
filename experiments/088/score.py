"""Statistics from independently regenerated measured states and actual actions."""
from run import *
cases={m+str(k):(k,d) for k in [8,32] for d,m in enumerate(['Motion','Tone'])}
P=np.eye(12)[np.random.default_rng(888).integers(12,size=(20000,12))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(P@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),int(SEEDS[x.argmin()])]
conditions=['Coupled','Blocked']
def masks(r):
    t=np.arange(N);ordinary=~np.isin(t,r['times'])
    out={w:(t>=a)&(t<b) for w,a,b in [
        ('Active',0,5120),('Familiar',0,3072),('Novel',3072,5120),('Switch',2304,4352),('Return',4352,5120),
        ('EarlyB',2304,2432),('LateB',2432,2816),('EarlyA',4352,4480),('LateA',4480,4864),
        ('Start',0,128),('Release',5120,6144),('EarlyRelease',5120,5248)]}
    out['Ordinary']=ordinary&out['Active'];out['Probe']=~ordinary
    out['OrdNovel']=ordinary&out['Novel']
    out['Updated']=out['Release']&(r['visit']>=3)
    return out
def trajectories(r):
    t=np.arange(N);choice=r['choice'];paid=r['reward'][t,choice]
    receipt=paid*r['ctx']
    due=np.zeros((2,M,N+8))
    for b in (3,7):due[:,:,b:b+N]+=receipt*(r['delay']==b)
    z=np.zeros((2,M,N+1,3))
    for u in t:
        prev=z[:,:,u];a=due[:,:,u+1]
        f=z[:,:,u+1]
        f[:,:,0]=1.8*np.tanh((.92*prev[:,:,0]+.34*a)/1.8) if r['tone'][u] else .84*prev[:,:,0]+.30*a
        f[:,:,1]=.68*prev[:,:,1]-.38*a;f[:,:,2]=.5*prev[:,:,2]+.9*a
        f+=r['noise'][u]
    return z,due,paid
def measures(r,z,paid):
    t=np.arange(N);p=r['times'];j=r['choice'];need=np.r_[r['need'],0]
    x=z[:,:,np.arange(N+1),need]
    base=x[:,:,:N];measured=base.copy()
    effect=1.5*r['cmd'][0]@r['motor']
    measured[0,:5,p]+=effect[:,np.arange(len(p)),need[p]].T
    at=(measured-r['goal'])**2;rest=(base-r['goal'])**2
    util=paid-2*at*(t<END)
    util[:,:5,p]-=.05
    dest=t+r['horizon'];actual=np.take_along_axis(x,np.minimum(dest,N),axis=2)
    v=r['projection']
    cos=(v*r['mix'][need[:N:B]]).sum(-1)/np.maximum(1e-15,np.linalg.norm(v,axis=-1))
    current=(z@r['mix'][:3]+r['extra']@r['mix'][3:])[:,:,:N]
    estimate=(v.repeat(B,axis=2)*current).sum(-1)
    return dict(utility=util,payoff=paid,rest=rest,error=at,regret=r['reward'].max(1)-paid,
        align=cos.repeat(B,2),level=(base-estimate)**2,hit=r['horizon']==r['delay'],
        forecast=(actual-r['future'])**2,mature=dest<=N,changed=j!=j[:,6:7],port=r['port']==abs(r['truth'][0]).argmax(1),
        mute=paid[:,0]-r['reward'][t,r['muted']],uniform=paid[:,0]-r['reward'][t[:,None],r['forced']].mean(-1))
def row(s,k,d):
    r=read(s,k,d);z,_,paid=trajectories(r);v=measures(r,z,paid)
    out={}
    for w,mask in masks(r).items():
        assert mask.any()
        m=v['mature']&mask
        a=dict(count=int(mask.sum()),work=r['work'][mask].mean(),energy=r['energy'][mask].mean(),mature=m.sum(2))
        for key,val in v.items():
            if key=='mature' or (key in ('uniform','mute') and w not in ('Release','Updated','EarlyRelease')):continue
            a[key]=np.mean(val,axis=-1,where=m if key=='forecast' else mask)
        out[w]=a
    out['Motor']={n:r['diag'][:,:,2*k:,j].mean(-1) for j,n in enumerate(['separation','physical','motorError','effort'])}
    return out
pairs=[(0,j) for j in range(1,8)]+[(4,5),(7,6),(5,6),(1,5),(2,5)]
def summarize(k,d):
    rows=[row(s,k,d) for s in SEEDS];out={}
    for w in rows[0]:
        raw={x:np.stack([a[w][x] for a in rows]) for x in rows[0][w]}
        cmp={}
        for field in (['utility','payoff','level','rest'] if w!='Motor' else ['separation','physical','motorError']):
            v=raw[field]*(-1 if field in ['level','rest','motorError'] else 1)
            cmp[field]={}
            for i,j in pairs:
                if max(i,j)>=v.shape[-1]:continue
                u=v[:,:,i]-v[:,:,j]
                cmp[field][NAMES[i]+NAMES[j]]=[stat(u[:,0]),stat(u[:,1]),stat(u[:,0]-u[:,1])]
        for tag in ['mute','uniform']:
            if tag in raw:cmp[tag]=[stat(raw[tag][:,i]) for i in range(2)]
        out[w]=dict(raw={x:y.tolist() for x,y in raw.items()},means={x:y.mean(0).tolist() for x,y in raw.items()},**cmp)
    return out
def tests(z):
    checks={}
    for w in ['Active','Ordinary']:
        for pair in ['GivenGreedy','InformedRest','AskRandom','AskShift','AskStrong','AskRest']:
            checks[w+pair]=z[w]['utility'][pair][0][1]>0
    checks['Novel']=z['OrdNovel']['utility']['AskRest'][0][1]>0
    checks['Interaction']=z['Ordinary']['utility']['AskRandom'][2][1]>0
    checks['Level']=z['Ordinary']['level']['AskRandom'][0][1]>0
    checks['Separation']=z['Motor']['separation']['AskRandom'][0][1]>0
    for w in ('Release','EarlyRelease'):checks[w]=z[w]['payoff']['AskGreedy'][0][1]>-.05
    checks['memory']=z['Updated']['mute'][0][1]>0;checks['sensor']=z['Release']['uniform'][0][1]>0
    return checks
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==48
    Z={key:summarize(*args) for key,args in cases.items()}
    (BASE/'summary.json').write_text(json.dumps(Z,allow_nan=False))
    for key,z in Z.items():
        print(key,'failed',[n for n,x in tests(z).items() if not x])
        for w in ['Ordinary','Active','Probe','OrdNovel']:
            print(w,np.round(z[w]['means']['utility'][0],3))
