"""One transient motor intervention through locally learned panel responses."""
import numpy as np
from pm8.relevance import B,END,fit,step,batch,response,inputs,ridge
NAMES='Ask Random Strong Shift Informed Rest Greedy Given'.split()
M=len(NAMES)
def update(t,w,observed,cost,goal,history,panel,reference):
    idx=np.arange(max(0,t-327),t-7)
    last=idx[-128:];x=observed[:,last]
    y=cost[:,last]
    def adjust(v):
        err=(x@v[...,None])[...,0]-goal[last]
        delta=ridge(2*err[...,None]*x,(y-err**2)[...,None])[...,0]
        z=v+delta
        return z/np.maximum(1,np.linalg.norm(z,axis=-1,keepdims=True))
    w=adjust(w);alt=adjust(np.zeros_like(w))
    v=w.copy();v[7]=reference
    lag=idx[:,None]+np.arange(1,9)
    yy=np.einsum('mnhp,mp->mnh',panel[:,lag],v)
    xx=np.einsum('mnp,mp->mn',panel[:,idx],v)
    co=ridge(np.concatenate([history[:,idx],xx[...,None]],-1),yy)
    return w,alt,v,np.concatenate([co[:,:9],v[:,:,None]*co[:,9:]],axis=1)
def move(j,panel,goal,w,alt,maps,random,oracle):
    p=panel.shape[-1]
    def slope(v):return 2*((panel*v).sum(1)-goal)[:,None]*v
    a=slope(w);difference=a-slope(alt)
    query=difference.copy();query[2]=a[2]
    cmd=np.einsum('mij,mj->mi',maps,query)
    cmd[3]=np.roll(cmd[3],1)
    norm=np.linalg.norm(cmd,axis=1,keepdims=True)
    cmd=np.where((norm<1.e-10)|(j<2*p),random,cmd/np.maximum(norm,1.e-10))
    cmd[1]=random;cmd[4]=oracle
    return cmd,difference
def act(desc,cue,mem,sim,opts,pay,readings,explore,draw,ctx,noise,goal,delay,tone,mix,need,distress,extra,motor,times,polarity,random,blocked):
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
    measured=np.zeros_like(obs);alt=w.copy()
    physical=motor.copy()
    if blocked:physical[:,:2]=0.
    at=np.full(n,-1,int);at[times]=np.arange(len(times))
    cmd=np.zeros((5,len(times),p));delta=np.zeros_like(cmd)
    diag=np.zeros((5,len(times),4))
    gram=np.zeros((5,p,p));cross=gram.copy()
    motors=[];others=[]
    for t in range(0,n,B):
        sl=slice(t,t+B);a=opts[sl]
        f=fit(g);high=fit(h).reshape(M,36,8);port=fit(ports)
        if t:w,alt,direction,coef=update(t,w,measured,cost,goal,history,obs,mix[need[t]])
        maps=np.linalg.solve(gram+np.eye(p),cross)
        motors.append(maps);others.append(alt)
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
            measured[:,u]=obs[:,u]
            level=current[:,need[u]].copy()
            r=at[u]
            if r>=0:
                proposal,diff=move(r,obs[:5,u],goal[u],w[:5],alt[:5],maps,random[r],motor[:,need[u]])
                cmd[:,r]=proposal*polarity[r]
                offset=1.5*(cmd[:,r]@physical)
                level[:5]+=offset[:,need[u]]
                measured[:5,u]+=offset@mix
                delta[:,r]=measured[:5,u]-obs[:5,u]
                # Only measured differences and executed commands enter the local map.
                gram+=cmd[:,r,:,None]*cmd[:,r,None,:]
                cross+=cmd[:,r,:,None]*delta[:,r,None,:]
                guessed=np.einsum('mi,mij->mj',cmd[:,r],maps)
                diag[:,r,0]=2*abs((diff*delta[:,r]).sum(1))
                diag[:,r,1]=4*abs((current[:5,need[u]]-goal[u])*offset[:,need[u]])
                diag[:,r,2]=np.square(guessed-delta[:,r]).sum(1)
                diag[:,r,3]=np.square(cmd[:,r]).sum(1)
            cost[:,u]=(level-goal[u])**2+distress[u]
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
        w=np.stack(ws,1),fast=np.stack(allweights,1),obs=obs,measured=measured,cmd=cmd,diag=diag,alt=np.stack(others,1),maps=np.stack(motors,1))
