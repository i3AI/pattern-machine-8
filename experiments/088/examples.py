"""Audit, recompute all registered statistics and save matched episodes."""
from audit import *
def review(r,logs,paid,k):
    t=np.arange(N);p=r['times'];need=np.r_[r['need'],0];g=r['goal'];hz=r['horizon']
    z=np.stack([v['state'] for v in logs])
    actual=np.take_along_axis(z,need[None,None,:,None],axis=3)[...,0]
    x=actual[:,:,:N];panel=np.stack([v['measured'][:,:N] for v in logs])
    measured=(panel*r['mix'][r['need']]).sum(-1)
    err=(measured-g)**2;rest=(x-g)**2
    eq(err,np.stack([v['cost'] for v in logs])-r['distress'])
    effort=np.zeros_like(err);effort[:,:5,p]=1
    value=paid.copy();value[:,:,:END]-=2*err[:,:,:END]+.05*effort[:,:,:END]
    eq(measured[:,:,np.delete(t,p)],x[:,:,np.delete(t,p)])
    eq(measured[1],x[1])
    eq(value[0,5:],value[1,5:])
    v=r['projection'].repeat(B,axis=2);w=np.stack([a['alt'].repeat(B,axis=1) for a in logs])
    coords=v@r['mix'].T;mag=np.linalg.norm(coords,axis=-1)
    cos=np.divide(coords[:,:,t,need[:N]],mag,out=np.zeros_like(mag),where=mag>0)
    dest=hz+t;mature=dest<=N
    future=actual[np.arange(2)[:,None,None],np.arange(M)[None,:,None],dest.clip(max=N)]
    issued=np.stack([a['issued'] for a in logs])
    raw=dict(utility=value,payoff=paid,rest=rest,error=err,regret=r['reward'].max(1)-paid,
        align=cos,level=(x-issued)**2,hit=hz==r['delay'],forecast=(future-r['future'])**2,
        changed=r['choice']!=r['choice'][:,6,None],port=r['truth'][0,t,r['port']]!=0)
    out={}
    windows=dict(Active=t[:5120],Familiar=t[:3072],Novel=t[3072:5120],Switch=t[2304:4352],Return=t[4352:5120],
         EarlyB=t[2304:2432],LateB=t[2432:2816],EarlyA=t[4352:4480],LateA=t[4480:4864],Start=t[:128],
         Release=t[5120:],EarlyRelease=t[5120:5248],Ordinary=np.setdiff1d(t[:5120],p),Probe=p,
         OrdNovel=np.setdiff1d(t[3072:5120],p),Updated=t[5120:][r['visit'][5120:]>2])
    for name,idx in windows.items():
        a=dict(count=len(idx),mature=mature[:,:,idx].sum(2),work=r['work'][idx].mean(),energy=r['energy'][idx].mean())
        for key,arr in raw.items():
            if key=='forecast':a[key]=np.array([[line[idx][ok[idx]].mean() for line,ok in zip(b,c)] for b,c in zip(arr,mature)])
            else:a[key]=arr[:,:,idx].mean(2)
        if idx.min()>=5120:
            a['mute']=paid[:,0,idx].mean(-1)-r['reward'][idx,r['muted'][:,idx]].mean(1)
            a['uniform']=paid[:,0,idx].mean(-1)-r['reward'][idx[:,None],r['forced'][:,idx]].mean((1,2))
        out[name]=a
    out['Motor']={key:r['diag'][:,:,2*k:,i].sum(2)/(640-2*k) for i,key in enumerate(['separation','physical','motorError','effort'])}
    incumbent=((panel*v).sum(-1)-g)**2;alternate=((panel*w).sum(-1)-g)**2
    cost=np.stack([a['cost'] for a in logs])
    mean=lambda arr:arr[:,:,:END].mean(2)
    free=mean(paid-2*rest);price=free-mean(value)
    eq(price[:,5:],0,1.e-9);eq(price[1,:5],.05/8,1.e-9)
    q=p[2*k:];normal=windows['Ordinary']
    diag=dict(free=free,price=price,difference=abs(incumbent-alternate)[:,:,q].mean(2),
        incumbent=((incumbent-cost)**2)[:,:,q].mean(2),alternative=((alternate-cost)**2)[:,:,q].mean(2),
        ordinary=((incumbent-cost)**2)[:,:,normal].mean(2))
    return out,diag,(actual,measured,cos,future,incumbent,alternate)
def make(s,k,d):
    r,a,x,logs,due,paid=verify(s,k,d)
    data,diag,(actual,measured,cos,future,inc,alt)=review(r,logs,paid,k)
    def store(folder,obj):
        (BASE/folder/path(s,k,d).with_suffix('.json').name).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
    store('scores',[data,diag])
    examples=[]
    for b,l in enumerate(logs):
        tt=r['times'];normal=tt[2*k:]
        sep=r['diag'][b,0,:,0];q=sep[2*k:]
        cost=(measured[b,0,tt]-r['goal'][tt])**2-(actual[b,0,tt]-r['goal'][tt])**2
        moments=[normal[0],tt[np.searchsorted(tt,2304)],tt[np.searchsorted(tt,3072)],tt[np.searchsorted(tt,4352)],
            normal[q.argmax()],normal[abs(q-np.median(q)).argmin()],normal[cost[2*k:].argmax()],5120]
        rows=[]
        for u in moments:
            u=int(u);i=np.searchsorted(tt,u);block=u//B;sl=slice(u-12,u+17)
            pulse=u<END
            extra=np.zeros((M,4));motor=np.zeros((M,k))
            if pulse:extra[:5]=r['diag'][b,:,i];motor[:5]=r['cmd'][b,:,i]
            rows.append(dict(t=u,delay=int(r['delay'][u]),goal=r['goal'][u],ctx=int(r['ctx'][u]),law='Tone' if r['tone'][u] else 'Motion',
                level=actual[b,:,sl],targets=r['goal'][sl],offset=r['delay'][sl],panel=l['obs'][:,u],post=l['measured'][:,u],
                direction=l['projection'][:,block],truth=r['mix'][r['need'][u]],need=int(r['need'][u]),estimate=l['issued'][:,u],
                cos=cos[b,:,u],cost=l['cost'][:,u],pred=l['pred'][:,u],future=l['future'][:,u],actual=future[b,:,u],
                pay=r['reward'][u],choice=l['choice'][:,u],port=l['port'][:,u],horizon=r['horizon'][b,:,u],reading=x[0,u],
                cue=a['cue'][u],mem=r['mem'][u],receipt=paid[b,:,sl]*r['ctx'][sl],arrive=due[b,:,sl],
                diag=extra,motor=motor,measured=measured[b,:,u],inc=inc[b,:,u],alt=alt[b,:,u]))
        examples.append(rows)
    store('examples',examples)
    print('verified',s,k,d,flush=True)
if __name__=='__main__':make(*job(int(sys.argv[1])))
