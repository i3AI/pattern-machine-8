"""Independent trajectory and moment reconstruction. Exploratory forks never train."""
from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=5e-8,rtol=5e-8)
class Fit:
    def __init__(self,p,q,k=1):
        self.h=np.zeros((k,p+1,q))
        self.g=np.zeros((k,p+1,p+1))
        self.w=self.h.copy()
    def train(self,x,y):
        x=np.concatenate([np.ones_like(x[...,:1]),x],axis=-1)
        xt=x.swapaxes(1,2)
        self.h=.9*self.h+xt@y;self.g=.9*self.g+xt@x
        chol=np.linalg.cholesky(self.g+np.eye(self.g.shape[-1]))
        self.w=np.linalg.solve(chol.swapaxes(1,2),np.linalg.solve(chol,self.h))

def check_practice(a,x,y,r,i):
    p=a['u'].shape[1]; d=r['basis'].shape[-1];u=a['u']
    diff=x[1:]-x[:-1]
    select=Fit(p,p)
    select.train(u[None,:384],diff[None,:384])
    left,values,right=np.linalg.svd(select.w[0,1:])
    truth=diff[384:768]@right.T
    pred=u[384:768]@select.w[0,1:]@right.T
    keep=(truth**2).sum(0)>((truth-pred)**2).sum(0)
    P=r['basis'][i]
    check(P@P.T,left[:,keep]@left[:,keep].T)
    check(np.abs(P[:,:sum(keep)].T@left[:,keep]),np.eye(sum(keep)))
    lower=Fit(d,p);reader=Fit(d,8)
    for t in range(768,C,32):
        j=slice(t,t+32)
        reader.train((x[j]@lower.w[0,1:].T)[None],y[None,j])
        lower.train((u[j]@P)[None],diff[None,j])
    check(r['b'][i],lower.w[0,1:]);check(r['reader'][i],reader.w[0])
    z=x[C:F+1]@lower.w[0,1:].T
    motion=u[C:F]@P
    features=np.einsum('tmi,tmj->tij',motion.reshape(192,8,d),np.diff(z,axis=0).reshape(192,8,d))/8
    return features.reshape(192,-1),z[1:].reshape(192,8,d).mean(1)

def verify_channel(x,key,r,j):
    centered=x-x.mean(axis=1,keepdims=True)
    cross=centered[0].T@centered[1]
    axes=r[key+'_axis']
    normalized=axes/np.linalg.norm(axes,axis=1,keepdims=True)
    top=np.linalg.svd(cross,compute_uv=False)[0]
    check(cross@normalized[1],top*normalized[0]);check(cross.T@normalized[0],top*normalized[1])
    projections=np.einsum('bti,bi->bt',x,normalized)
    sd=projections.std(1,keepdims=True).clip(1e-6)
    check(axes,normalized/sd)
    check(r[key+'_bias'],-projections.mean(1,keepdims=True)/sd)
    score=(projections-projections.mean(1,keepdims=True))/sd
    check(score.clip(-2,2),r['slow'][:,:,j])

def extract(s,p,c,r,i):
    a=draw(s,p,i)
    if i and c=='Shared':a['sign']=draw(s,p,0)['sign']
    k=int(a['active'].sum())
    assert k==4+2*((s-86900+i)%3)
    table=a['motors']
    check(table[0,:,:k].T@table[0,:,:k],np.eye(k))
    check(table[0,:,:k].T@table[1,:,:k],table[2,:,:k].T@table[0,:,:k])
    z=np.zeros((N+1,M,p));z[0]=a['init']
    cmd=np.concatenate((np.repeat(a['u'][:,None],M,axis=1),r['cmd'][i]))
    which=np.where(np.arange(N)<C,0,np.where(a['sign']<0,2,1))
    for t in range(N):
        z[t+1]=.99*z[t]+a['eps'][t]
        bg=.90*z[t,:,:k] if not i else 1.45*z[t,:,:k]-.72*z[t-1,:,:k]
        z[t+1,:,:k]=bg+cmd[t]@table[which[t],:,:k]+a['eps'][t,:k]
    x=z@a['sense']+a['nx'][:,None]
    y=z@a['panel']+a['ny'][:,None]
    features=check_practice(a,x[:,0],y[:,0],r,i)
    check(x[TICKS],r['x'][i]);check(y[TICKS+1],r['y'][i])
    errors=np.mean((y[G+1:]-a['goal'][:,None])**2,2)+np.sum(cmd[G:]**2,2)/160
    check(errors,r['loss'][i,:,:,0])
    v=cmd@r['basis'][i];code=x@r['b'][i].T
    def packets(codes,acts):
        motion=acts.reshape(-1,8,M,v.shape[-1])
        changes=np.diff(codes,axis=0).reshape(motion.shape)
        active=np.einsum('tkmi,tkmj->tmij',motion,changes).reshape(len(motion),M,-1)/8
        passive=codes[1:].reshape(motion.shape).mean(1)
        return np.stack([active@r['act_axis'][i]+r['act_bias'][i],passive@r['sense_axis'][i]+r['sense_bias'][i]],-1).clip(-2,2)
    packet=packets(code[F-8:],v[F-8:])
    # Diagnostic packet under practice commands, using the same innovations as the original.
    starts=np.arange(H,N-8,8)
    alt=np.random.default_rng([s,p,i,690]).choice([-.4,.4],(len(starts),8,p))
    prev=z[starts-1,0];state=z[starts,0]
    readings=[code[starts,0]]
    for offset in range(8):
        t=starts+offset
        future=.99*state+a['eps'][t]
        future[:,:k]=(.9*state[:,:k] if not i else 1.45*state[:,:k]-.72*prev[:,:k])+a['eps'][t,:k]
        future+=np.einsum('ti,tij->tj',alt[:,offset],table[which[t]])
        readings.append((future@a['sense']+a['nx'][t+1])@r['b'][i].T)
        prev,state=state,future
    fa=np.einsum('tmi,tmj->tij',alt@r['basis'][i],np.diff(np.stack(readings,1),axis=1)).reshape(len(starts),-1)/8
    alternative=(fa@r['act_axis'][i]+r['act_bias'][i]).clip(-2,2)
    orientation=np.sign(np.corrcoef(r['slow'][i,:,0],a['sign'][C:F].reshape(-1,8).mean(1))[0,1])
    return a,z,y,cmd,which,features,v,code,packet,alternative,orientation
def diagnostic_file(s,p,c):return BASE/'diagnostic'/path(s,p,c).name
def verify(s,p,c):
    r=load(s,p,c)
    assert (s,p,c)==(r['seed'],r['p'],r['c'])
    arms=[extract(s,p,c,r,i) for i in range(2)]
    for j,key in enumerate(['act','sense']):verify_channel(np.stack([a[5][j] for a in arms]),key,r,j)
    starts=np.arange(F-8,N,8)
    solo=(starts>=G)&(starts<H)
    enabled=np.stack([~solo | ((starts-G)//32%2==i) for i in range(2)])
    past=[]
    for i,arm in enumerate(arms):
        refs=np.maximum.accumulate(np.where(enabled[i],np.arange(len(starts)),0))
        past.append(arm[8][refs])
    summaries=[]
    for i,(a,z,y,cmd,which,_,v,code,packet,other,orientation) in enumerate(arms):
        P=r['basis'][i];reader=r['reader'][i]
        d=P.shape[1];fit=Fit(4*d,d,M)
        old=past[i][:-1]
        source=np.where(enabled[i,:-1,None,None],old,past[1-i][:-1])
        context=source[:,:,0].copy()
        context[:,1]=old[:,1,0]
        context[:,2]*=np.where(enabled[i,:-1],1,-1)
        context[:,3]=source[:,3,1];context[:,4]=context[:,6]=0
        context=np.repeat(context,8,axis=0);context[:,5]=a['sign'][F:]
        check(context[G-F:],r['context'][i]);check(old[(TICKS-F)//8],r['local'][i])
        check(code[TICKS],r['code'][i])
        def decision(prior,base,slope,signals,goals,can):
            effects=base+signals[...,None,None]*slope
            err=goals-prior@reader[1:]-reader[0]
            gradient=np.einsum('tmi,tmji->tmj',err@reader[1:].T,effects)@P.T
            factor=np.minimum(1,np.sqrt(8/np.maximum(1e-14,np.sum(gradient**2,axis=2))))
            return .45*gradient*factor[...,None]*can[:,None,None],effects
        altcost=[]
        for t in range(F,N,32):
            j=slice(t,t+32);ix=np.arange(t,t+32);signal=context[t-F:t-F+32]
            history=np.concatenate((code[j],code[t-1:t+31]),axis=-1)
            design=np.concatenate((history,v[j],v[j]*signal[...,None]),axis=-1)
            if t>=G:
                prior=fit.w[:,0]+np.einsum('tmi,mij->tmj',history,fit.w[:,1:1+2*d])
                base=fit.w[:,1+2*d:1+3*d];slope=fit.w[:,1+3*d:]
                can=(ix>=H)|((ix-G)//32%2==i)
                goal=a['goal'][ix-G,None]
                expected,effect=decision(prior,base,slope,signal,goal,can)
                expected[:,6]=0;check(expected,cmd[j])
                pred=(prior+np.einsum('tmi,tmij->tmj',v[j],effect))@reader[1:]+reader[0]
                pred[:,6]=0
                check(np.mean((pred-y[ix+1])**2,axis=2),r['loss'][i,ix-G,:,1])
                choices=old[(ix-F)//8,0,0,None]
                if t>=H:
                    choices=np.column_stack((choices,other[np.maximum((ix-H)//8-1,0)],orientation*a['sign'][ix]))
                alt,_=decision(prior[:,:1],base[:1],slope[:1],choices,goal,can)
                altpanel=y[ix+1,0,None]+((alt-cmd[j,:1])@a['motors'][which[ix]])@a['panel']
                cost=((altpanel-goal)**2).mean(2)+(alt**2).sum(2)/160
                check(cost[:,0],r['fork'][i,ix-G])
                if t>=H:altcost.append(cost[:,1:])
                for k in np.flatnonzero((TICKS>=t)&(TICKS<t+32)):
                    q=TICKS[k]-t
                    check(pred[q],r['pred'][i,k]);check(prior[q],r['prior'][i,k])
                    check(alt[q,0],r['altcmd'][i,k])
            fit.train(design.swapaxes(0,1),code[t+1:t+33].swapaxes(0,1))
        mean=a['sign'][H:N-8].reshape(-1,8).mean(1)
        score=old[(H+8-F)//8:,0,0]
        summaries.append(dict(factual=score,random=other,orientation=orientation,mean=mean,
                            energy=np.sum(cmd[H:N-8,0]**2,1).reshape(-1,8).mean(1),
                            costs=np.concatenate(altcost)[8:]))
    np.savez_compressed(diagnostic_file(s,p,c),**{k:np.stack([q[k] for q in summaries]) for k in summaries[0]})
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for s in SEEDS:verify(s,p,c)
    print(p,c,'independent replay passed',flush=True)
