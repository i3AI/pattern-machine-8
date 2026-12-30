"""A consequence-sensitive coordinate over delayed, unlabeled panel observations."""
import numpy as np
from pm8.commitment import B,END,response,inputs,fit,step,batch
NAMES='Recode Carry Wide Predict Effect Mispaired Greedy Given'.split()
M=len(NAMES)
def ridge(x,y):
    a=x.swapaxes(-1,-2)
    return np.linalg.solve(a@x+np.eye(x.shape[-1]),a@y)
def learn(t,w,obs,cost,goal,history,issued,reference):
    # The eight outcomes for each of these origins are available now.
    idx=np.arange(max(0,t-327),t-7)
    last=idx[-128:]
    x=obs[:,last]
    y=cost[:,last].copy()
    y[5]=np.roll(y[5],len(last)//2)
    err=(x@w[...,None])[...,0]-goal[last]
    delta=ridge(2*err[...,None]*x,(y-err**2)[...,None])[...,0]
    w=w+delta
    w/=np.maximum(1,np.linalg.norm(w,axis=1,keepdims=True))
    direction=w.copy()
    direction[7]=reference
    lag=idx[:,None]+np.arange(1,9)
    now=obs[:,idx];later=obs[:,lag]
    raw=np.concatenate([history[:,idx],now],-1)
    # Give the unsupervised projections the best polarity according to their own local fit.
    pred=now[3]@ridge(now[3],later[3,:,0])
    v=np.linalg.eigh(pred.T@pred)[1][:,-1]
    changes=ridge(raw[4],later[4].reshape(len(idx),-1))[8].reshape(8,-1)
    u=changes[np.linalg.norm(changes,axis=1).argmax()]
    u=u/max(1.e-12,np.linalg.norm(u))
    for i,a in [(3,v),(4,u)]:direction[i]=a if a@w[i]>=0 else -a
    yy=np.einsum('mnhp,mp->mnh',later,direction)
    xx=np.einsum('mnp,mp->mn',now,direction)
    # The boundary panel is available before the forecast fit. Issue its scalar now.
    issued[1,t]=(obs[1,t]*direction[1]).sum()
    yy[1]=issued[1,lag];xx[1]=issued[1,idx]
    compressed=np.concatenate([history[:,idx],xx[...,None]],-1)
    co=ridge(compressed,yy)
    # Collapse the fitted scalar input map back onto the panel to share the inference path.
    coef=np.concatenate([co[:,:9],direction[:,:,None]*co[:,9:]],axis=1)
    coef[2]=ridge(raw[2],yy[2])
    return w,direction,coef

def act(desc,cue,mem,sim,opts,pay,readings,explore,draw,ctx,noise,goal,delay,tone,mix,need,distress,extra):
    n=len(ctx);p=len(mix)
    code=desc[0][1];teach=desc[1][1]
    g=np.zeros((M,7,7));h=np.zeros((M,289,289));ports=np.zeros((M,4,37,37))
    w=np.zeros((M,p));direction=w.copy();direction[7]=mix[0]
    coef=np.zeros((M,9+p,8));due=np.zeros((M,n+9))
    history=np.zeros((M,n,9));history[:,:,0]=1
    obs=np.zeros((M,n+1,p));cost=np.zeros((M,n));issued=np.zeros_like(cost)
    state=np.zeros((M,n+1,3));choice=np.empty((M,n),np.int8)
    future=np.empty((M,n,8));pred=np.empty_like(future)
    muted=np.empty(n,np.int8);forced=np.empty((n,4),np.int8)
    allweights=[];selected=[];slow=[];ws=[];directions=[]
    i=np.arange(B);m=np.arange(M);mi=m[:,None]
    space=extra@mix[3:]
    for t in range(0,n,B):
        sl=slice(t,t+B);a=opts[sl]
        f=fit(g);high=fit(h).reshape(M,36,8);port=fit(ports)
        if t:w,direction,coef=learn(t,w,obs,cost,goal,history,issued,mix[need[t]])
        allweights.append(np.concatenate([f,high.reshape(M,-1),port.reshape(M,-1)],1))
        slow.append(coef);ws.append(w);directions.append(direction)
        slopes,sel,x,phi,terms,base,scores=inputs(code[sl],f,high,port,a,cue[sl],mem[sl],sim[sl],readings[sl],explore[sl],draw[sl])
        pred[:,sl]=scores;selected.append(sel)
        hz=abs(coef[:,8]).argmax(1)
        link=coef[m,:,hz]
        for u in range(t,t+B):
            b=u-t
            issued[:,u]=(obs[:,u]*direction).sum(1)
            hist=history[:,u]
            forecast=(hist[:,:8]*link[:,:8]).sum(1)+(obs[:,u]*link[:,9:]).sum(1)
            future[:,u]=forecast[:,None]+scores[:,b]*ctx[u]*link[:,8,None]
            val=scores[:,b].copy()
            if u<END:
                val-=2*(future[:,u]-goal[u])**2
                val[6]=scores[6,b]
            j=val.argmax(1);choice[:,u]=j
            hist[:,8]=ctx[u]*pay[u,j]
            if u+1<n:
                history[:,u+1,1]=hist[:,8]
                history[:,u+1,2:8]=hist[:,1:7]
            due[:,u+delay[u]]+=hist[:,8]
            current=state[:,u];arrival=due[:,u+1]
            cost[:,u]=(current[:,need[u]]-goal[u])**2+distress[u]
            new=state[:,u+1]
            new[:,0]=response(current[:,0],arrival,tone[u])
            new[:,1]=.68*current[:,1]-.38*arrival
            new[:,2]=.50*current[:,2]+.90*arrival
            new+=noise[u]
            obs[:,u+1]=new@mix[:3]+space[u+1]
        j=choice[:,sl];paid=pay[sl][i,j]
        g=step(g,phi[mi,i,j],paid,.8)
        if t:h,ports=batch(h,ports,*pending)
        pending=(np.broadcast_to(teach[sl],(M,B,36)),a[i,j],paid,sel,x[mi,i,j],paid-base[mi,i,j])
        muted[sl]=(scores[0]-terms[0,:,:,1:4].sum(-1)).argmax(-1)
        allread=readings[sl]@a.swapaxes(-1,-2)
        forced[sl]=(base[0,:,None]+f[0,5]*slopes[0,:,:,None]*allread).argmax(-1)
    return dict(state=state,choice=choice,port=np.concatenate(selected,1).astype('b'),muted=muted,forced=forced,
        pred=pred,future=future,issued=issued,cost=cost,coeff=np.stack(slow,1),projection=np.stack(directions,1),
        w=np.stack(ws,1),fast=np.stack(allweights,1),obs=obs)
