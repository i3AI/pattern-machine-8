"""A delayed outcome learner over factual production by the ongoing 085 worker."""
import numpy as np
from pm8.contact import fit
from pm8.transfer import step
from pm8.reconsider import batch,B
NAMES='Return Expect Direct Empty Next Swap Greedy Physics'.split()
M=len(NAMES)
END=5120
def response(x,total,tone):
    if tone:return 1.8*np.tanh((.92*x+.34*total)/1.8)
    return .84*x+.30*total
def inputs(v,f,w,p,opts,cue,mem,sim,readings,explore,draw):
    i=np.arange(B)
    slopes=v@p.swapaxes(1,2)
    port=np.where(explore,draw,np.abs(slopes).argmax(-1))
    x=(opts[None]*readings[i,port][:,:,None]).sum(-1)
    u=(opts*mem[:,None]).sum(-1);s=sim[:,None]
    phi=np.empty((M,B,8,6))
    phi[...,0]=(opts*cue[:,None]).sum(-1)
    phi[...,1:4]=np.stack([u,u*s,u*s*s],-1)
    phi[...,4]=((v@w)[:,:,None,:]*opts).sum(-1)
    phi[...,5]=x*slopes[np.arange(M)[:,None],i,port][:,:,None]
    terms=phi*f[:,None,None,:]
    base=terms[...,:5].sum(-1)
    return slopes,port,x,phi,terms,base,base+terms[...,5]
def run(desc,cue,mem,sim,opts,pay,readings,explore,draw,ctx,noise,goal,delay,tone,details=False):
    n=len(goal);code=desc[0][1];teach=desc[1][1]
    g=np.zeros((M,7,7));h=np.zeros((M,289,289));ports=np.zeros((M,4,37,37))
    # Pad smaller predictors with zero inputs. Greedy has a passive diagnostic forecast.
    q=np.zeros((7,23,23));train=np.zeros((7,n,15))
    level=np.zeros((M,n+1));due=np.zeros((M,n+9));past=np.zeros((M,7))
    choice=np.empty((M,n),np.int8);horizon=np.empty_like(choice)
    future=np.empty((M,n,8));pred=np.empty_like(future)
    muted=np.empty(n,np.int8);forced=np.empty((n,4),np.int8)
    allweights=[];betas=[];selected=[];slow=[];fast=[]
    i=np.arange(B);m=np.arange(M);mi=m[:,None];forecast_idx=m[:7];lag=np.arange(1,9)
    for t in range(0,n,B):
        sl=slice(t,t+B);a=opts[sl]
        f=fit(g);w=fit(h).reshape(M,36,8);p=fit(ports)
        if t:
            new=np.arange(max(0,t-B-7),t-7)
            z=np.concatenate([train[:,new],level[:7,new[:,None]+lag]],2)
            q=.8*q+z.swapaxes(1,2)@z
        L=np.linalg.solve(q[:,:15,:15]+np.eye(15),q[:,:15,15:])
        allweights.append(np.concatenate([f,w.reshape(M,-1),p.reshape(M,-1)],1))
        slow.append(L)
        slopes,sel,x,phi,terms,base,scores=inputs(code[sl],f,w,p,a,cue[sl],mem[sl],sim[sl],readings[sl],explore[sl],draw[sl])
        selected.append(sel);pred[:,sl]=scores
        if details:betas.append(slopes);fast.append(phi)
        # Compute present action-dependent contributions for 8 horizons. No later outcome is read.
        dose=scores[:7]*ctx[sl,None]
        dose[5]=np.roll(dose[5],1,axis=1)
        effect=dose[:,:,:,None]*L[:,None,None,9,:]
        effect[2]=(ctx[sl,None,None]*phi[2])@L[2,9:]
        # Center against the first option before computing variance, so identical rows tie.
        pick=np.var(effect-effect[:,:,:1],axis=2).argmax(-1)
        pick[4]=0
        horizon[:7,sl]=pick+1;horizon[7,sl]=delay[sl]
        contribution=np.take_along_axis(effect,pick[:,:,None,None],axis=3)[...,0]
        mute=scores[0]-terms[0,:,:,1:4].sum(-1)
        mute_eff=mute[:,:,None]*ctx[sl,None,None]*L[0,9]
        mute_h=np.var(mute_eff-mute_eff[:,:1],axis=1).argmax(-1)
        for b in range(B):
            t0=t+b;now=level[:,t0];D=delay[t0];law=tone[t0]
            hist=train[:,t0,:9];hist[:,0]=1;hist[:,1]=now[:7];hist[:,2:]=past[:7];hist[3,2:]=0
            offset=(hist[:,:,None]*L[:,:9]).sum(1)
            est=future[:,t0]
            est[:7]=offset[forecast_idx,pick[:,b],None]+contribution[:,b]
            # Physics uses only previously scheduled arrivals and today's held law.
            phys=now[7]
            for dt in range(1,D):phys=response(phys,due[7,t0+dt],law)
            est[7]=response(phys,due[7,t0+D]+ctx[t0]*scores[7,b],law)
            val=scores[:,b].copy()
            if t0<END:
                val-=2*(est-goal[t0])**2
                val[6]=scores[6,b]
                silent=offset[0,mute_h[b]]+mute_eff[b,:,mute_h[b]]
                muted[t0]=(mute[b]-2*(silent-goal[t0])**2).argmax()
            else:muted[t0]=mute[b].argmax()
            j=val.argmax(1);choice[:,t0]=j
            received=pay[t0,j]*ctx[t0]
            train[:,t0,9]=received[:7]
            train[1,t0,9]=dose[1,b,j[1]]
            train[2,t0,9:]=ctx[t0]*phi[2,b,j[2]]
            past[:,1:]=past[:,:-1].copy();past[:,0]=received
            due[:,t0+D]+=received
            level[:,t0+1]=response(now,due[:,t0+1],law)+.08*noise[t0]
        j=choice[:,sl];obs=pay[sl][i,j]
        g=step(g,phi[mi,i,j],obs,.8)
        if t:h,ports=batch(h,ports,*pending)
        pending=(np.broadcast_to(teach[sl],(M,B,36)),a[i,j],obs,sel,x[mi,i,j],obs-base[mi,i,j])
        # These pay-only replays are used on release, after the factual choices.
        allread=readings[sl]@a.swapaxes(-1,-2)
        forced[sl]=(base[0,:,None]+f[0,5]*slopes[0,:,:,None]*allread).argmax(-1)
    logs=dict(level=level,choice=choice,horizon=horizon,port=np.concatenate(selected,1).astype('b'),
        muted=muted,forced=forced,pred=pred,future=future)
    extra=(np.concatenate(betas,1),np.concatenate(fast,1)) if details else ()
    return logs,(np.stack(allweights),np.stack(slow)),extra
