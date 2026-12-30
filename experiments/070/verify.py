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

def extract(s,p,c,r,i):
    a=draw(s,p,i)
    if i and c=='Shared':a['sign']=draw(s,p,0)['sign']
    k=int(a['active'].sum())
    assert k==4+2*((s-87000+i)%3)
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
    return a,z,y,cmd,which,features,v,code

def split(r,i,v,code):
    d=v.shape[-1]
    history=np.concatenate((code[C:F,0],code[C-1:F-1,0],v[C:F,0]),axis=-1)
    future=code[C+1:F+1,0]
    pooled=Fit(3*d,d)
    pooled.train(history[None],future[None])
    residual=future-history@pooled.w[0,1:]-pooled.w[0,0]
    features=np.einsum('ti,tj->tij',history[:,2*d:],residual).reshape(192,8,-1).mean(1)
    features-=features.mean(0)
    axis=r['axis'][i]
    val=features@axis
    check(axis@axis,1);check(np.linalg.norm(val),np.linalg.svd(features,compute_uv=False)[0])
    check(np.where(val<0,-1,1),r['sign'][i])
    ext=np.column_stack((history,history[:,2*d:]*np.repeat(r['sign'][i],8)[:,None]))
    initial=Fit(4*d,d)
    initial.train(ext[None],future[None])
    residual=future-ext@initial.w[0,1:]-initial.w[0,0]
    check(r['var'][i],max(1e-6,(residual**2).sum()/len(ext)/max(1,np.linalg.matrix_rank(r['basis'][i]))))
    fit=Fit(4*d,d,M)
    for name in ('g','h','w'):getattr(fit,name)[:R]=getattr(initial,name)
    return fit,initial.w[0]

def decision(prior,effect,goal,reader,P):
    delta=(goal-prior@reader[1:]-reader[0])@reader[1:].T
    step=np.einsum('...j,...ij->...i',delta,effect)@P.T
    return step*(.45*np.minimum(1,np.sqrt(8/np.maximum(1e-18,(step*step).sum(-1,keepdims=True)))))

def branches(arm,r,i,starts,w,h):
    # Batched alternative eight-tick histories, one row per handoff.
    a,z,y,cmd,which,_,v,code=arm
    k=a['active'].sum();d=v.shape[-1];P=r['basis'][i];reader=r['reader'][i]
    prev=z[starts-1,0,None];state=z[starts,0,None]
    old=np.repeat(code[starts-1,0,None],4,axis=1);now=np.repeat(code[starts,0,None],4,axis=1)
    data=[]
    for off in range(8):
        ix=starts+off;goal=a['goal'][ix-G,None]
        baseline=w[:,None,0]+np.concatenate((now,old),axis=2)@w[:,1:1+2*d]
        slope=w[:,None,1+2*d:1+3*d]+h[...,None,None]*w[:,None,1+3*d:]
        act=decision(baseline,slope,goal,reader,P)
        check(act[:,0],cmd[ix,0])
        dest=.99*state
        dest[...,:k]=.9*state[...,:k] if not i else 1.45*state[...,:k]-.72*prev[...,:k]
        dest=dest+a['eps'][ix,None]+act@a['motors'][which[ix]]
        view=(dest@a['sense']+a['nx'][ix+1,None])@r['b'][i].T
        actual=dest@a['panel']+a['ny'][ix+1,None]
        effort=(act**2).sum(2)
        cost=((actual-goal)**2).mean(2)+effort/160
        check(cost[:,0],r['loss'][i,ix-G,0,0])
        center=baseline+(act@P)@w[:,1+2*d:1+3*d]
        delta=(act@P)@w[:,1+3*d:]
        separation=(delta*delta).sum(2)/r['var'][i]
        post=np.tanh(np.arctanh(h)+np.sum((view-center)*delta,2)/r['var'][i])
        check(post[:,0],r['beliefs'][i,ix-F,0])
        data.append(np.stack([h,effort,separation,post,cost],-1))
        prev,state=state,dest
        old,now=now,view
        h=.9*post
    return np.stack(data,1)

def verify(s,p,c):
    r=load(s,p,c)
    assert (s,p,c)==(r['seed'],r['p'],r['c'])
    arms=[extract(s,p,c,r,i) for i in range(2)]
    cal=np.stack([arm[5][0] for arm in arms])
    centered=cal-cal.mean(axis=1,keepdims=True)
    cross=centered[0].T@centered[1]
    axes=r['pair']
    dual=axes/np.linalg.norm(axes,axis=1,keepdims=True)
    top=np.linalg.svd(cross,compute_uv=False)[0]
    check(cross@dual[1],top*dual[0]);check(cross.T@dual[0],top*dual[1])
    check(np.einsum('bti,bi->bt',centered,axes).std(1),np.ones(2))
    check(r['bias'][:,0],-np.sum(cal.mean(1)*axes,1))
    live=lambda t,i:(t<G)|(t>=H)|((t-G)//32%2==i)
    packet=[];starts=np.arange(F-8,N,8)
    for i,arm in enumerate(arms):
        d=arm[-1].shape[-1]
        diff=np.diff(arm[-1][F-8:,R],axis=0)
        feats=np.einsum('ti,tj->tij',arm[-2][F-8:,R],diff).reshape(len(starts),8,-1).mean(1)
        packet.append((feats@axes[i]+r['bias'][i,0]).clip(-2,2))
    posts=r['beliefs']
    link=(posts[0,:G-F]*posts[1,:G-F]).mean(0)
    check(link,r['r'][0]);check(link,r['r'][1])
    stored=np.zeros((63,8,4,5))
    for i,(a,z,y,cmd,which,_,v,code) in enumerate(arms):
        P=r['basis'][i];reader=r['reader'][i]
        fit,initial=split(r,i,v,code)
        ix=np.arange(F,N)
        old=np.concatenate((np.zeros((2,1,R)),posts[:,:-1]),axis=1)
        weight=link.copy();weight[1]=0;weight[2]=np.sign(weight[2])
        replace=(live(ix,i)&~live(ix-1,i))[:,None]
        blend=replace*weight
        h=.9*(old[i]*(1-abs(blend))+old[1-i]*blend)
        src=np.where(live(starts,i),packet[i],packet[1-i])
        signals=np.column_stack((h,np.repeat(src[:-1],8),a['sign'][ix],np.zeros((len(ix),2))))
        check(signals[G-F:],r['context'][i])
        check(code[TICKS],r['code'][i])
        hand=[];ws=[]
        for t in range(F,N,32):
            j=slice(t,t+32);ix=np.arange(t,t+32);signal=signals[t-F:t-F+32]
            w=fit.w
            hist=np.concatenate((code[j],code[t-1:t+31]),-1)
            prior=w[:,0]+np.einsum('tmi,mij->tmj',hist,w[:,1:1+2*d])
            base=w[:,1+2*d:1+3*d];slope=w[:,1+3*d:]
            middle=prior+np.einsum('tmi,mij->tmj',v[j],base)
            extra=np.einsum('tmi,mij->tmj',v[j],slope)
            outcome=code[t+1:t+33]
            minus=((outcome[:,:R]-middle[:,:R]+extra[:,:R])**2).sum(2)
            plus=((outcome[:,:R]-middle[:,:R]-extra[:,:R])**2).sum(2)
            revised=np.tanh(np.arctanh(signal[:,:R])+(minus-plus)/(4*r['var'][i]))
            revised[:,5]=np.where(np.any(extra[:,5]!=0,axis=1),np.sign(revised[:,5]),signal[:,5])
            check(revised,posts[i,t-F:t-F+32])
            if t>=G:
                can=live(ix,i)
                goal=a['goal'][ix-G,None]
                u=decision(prior,base+signal[...,None,None]*slope,goal,reader,P)
                u[:,9]=0;u[~can]=0
                check(u,cmd[j])
                pred=(middle+signal[...,None]*extra)@reader[1:]+reader[0]
                pred[:,9]=0
                check(((pred-y[ix+1])**2).mean(2),r['loss'][i,ix-G,:,1])
                own=.9*old[i,ix-F,0]
                alt=decision(prior[:,0],base[0]+own[:,None,None]*slope[0],goal[:,0],reader,P)
                alt[~can]=0
                panel=y[ix+1,0]+np.einsum('ti,tij->tj',alt-u[:,0],a['motors'][which[j]])@a['panel']
                check(((panel-goal[:,0])**2).mean(1)+(alt**2).sum(1)/160,r['fork'][i,ix-G])
                for k in np.flatnonzero((TICKS>=t)&(TICKS<t+32)):
                    for field,val in [('altcmd',alt),('pred',pred),('prior',prior),('center',middle),('change',extra)]:
                        check(val[TICKS[k]-t],r[field][i,k])
                if G<t<H and can[0]:hand.append(t);ws.append(w[0].copy())
            train=signal.copy();train[:,:R]=revised;train[:,3]=signal[:,3]
            design=np.concatenate((hist,v[j],v[j]*train[...,None]),axis=-1)
            fit.train(design.swapaxes(0,1),outcome.swapaxes(0,1))
            fit.w[4]=initial
        hand=np.array(hand)
        starts_h=np.column_stack((signals[hand-F,0],.9*np.sign(link[0])*old[1-i,hand-F,0],np.tile([.9,-.9],(len(hand),1))))
        stored[(hand-G)//32-1]=branches(arms[i],r,i,hand,np.stack(ws),starts_h)
    np.savez_compressed(BASE/'diagnostic'/path(s,p,c).name,trace=stored)
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for s in SEEDS:verify(s,p,c)
    print(p,c,'independent replay passed',flush=True)
