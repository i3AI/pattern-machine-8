"""Competition on recurrent motor responses. Deferred teaching never changes an issued choice."""
import numpy as np
from pm8.contact import fit
from pm8.transfer import step
B=64
NAMES='Part Whole Fixed Now Raw Late Dual Recall Pool Family Mute Shift Uniform'.split()
def code(q,bank):
    x=np.maximum(0,q@bank.T)**8
    return x/np.maximum(1.e-100,np.linalg.norm(x,axis=-1,keepdims=True))
def descriptions(q,completed,cuts,recalled,family,s,k):
    n=len(q);t=np.arange(1,n+1)*12
    end=np.searchsorted(cuts,t)
    reply=np.where(np.r_[cuts,t[-1]+200][end]+20<=t+96,end,-1)
    rng=np.random.default_rng([85,s,k])
    p=rng.normal(size=(36,6));p/=np.linalg.norm(p,axis=1,keepdims=True)
    fixed=(p[:,:,None]*p[:,None]).reshape(36,36)
    bank=np.stack([fixed,fixed,fixed]);mean=bank[:2].copy()
    issued=np.zeros((10,n,36));issued[4:7]=q;issued[7]=recalled
    issued[8,:,0]=1;issued[9]=np.eye(36)[family]
    teaching=issued.copy()
    teaching[4]=np.where((reply>=0)[:,None],completed[reply],q)
    winners=[];states=[];j=0
    for t0 in range(0,n,B):
        while j<len(cuts) and cuts[j]+20<=12*t0:
            z=completed[j]
            a,b=np.argmax(bank[:2]@z,axis=1)
            mean[[0,1],[a,b]]=.95*mean[[0,1],[a,b]]+.05*z
            m=mean[0,a].reshape(6,6)
            u=np.linalg.eigh((m+m.T)*.5)[1][:,-1]
            bank[0,a]=np.outer(u,u).reshape(-1)
            bank[1,b]=mean[1,b]/np.linalg.norm(mean[1,b])
            winners.append((a,b));j+=1
        states.append(bank[:2].copy())
        g=slice(t0,t0+B)
        for c in range(3):
            issued[c,g]=code(q[g],bank[c])
            teaching[c,g]=code(teaching[4,g],bank[c])
    issued[3]=teaching[3]=issued[0]
    return issued,teaching,reply,np.array(winners,dtype='b'),np.stack(states)
def batch(h,ports,c,action,obs,port,x,res):
    m=len(h)
    h=step(h,(c[:,:,:,None]*action[:,:,None,:]).reshape(m,B,288),obs,.98)
    mask=port[:,None,:]==np.arange(4)[None,:,None]
    ports=step(ports,(c*x[:,:,None])[:,None]*mask[:,:,:,None],res[:,None]*mask,.98)
    return h,ports
def simulate(desc,cue,mem,sim,opts,pay,readings,explore,draw,full=False):
    issued,train=desc[:2];m,n,_=issued.shape
    g=np.zeros((m,7,7));h=np.zeros((m,289,289));ports=np.zeros((m,4,37,37))
    i=np.arange(B);mi=np.arange(m)[:,None]
    keep=np.arange(m)!=6
    log=[];weights=[];detail=[]
    for t in range(0,n,B):
        sl=slice(t,t+B);a=opts[sl];v=issued[:,sl]
        f=fit(g);w=fit(h).reshape(m,36,8);p=fit(ports)
        weights.append(np.concatenate([f,w.reshape(m,-1),p.reshape(m,-1)],1))
        lag=issued[0,t-B:t] if t else np.zeros((B,36))
        slopes=v@p.swapaxes(1,2)
        betas=np.concatenate([slopes,slopes[:1],(lag@p[0].T)[None]])
        sel=np.where(explore[sl],draw[sl],np.abs(betas).argmax(-1))
        # All factual contacts and actions are selected before any feedback.
        x=(a[None]*readings[sl][i,sel[:m]][:,:,None]).sum(-1)
        dot=lambda data:(a*data[:,None]).sum(-1)
        u=dot(mem[sl]);s=sim[sl,None]
        loc=np.stack([dot(cue[sl]),u,u*s,u*s*s],-1)
        phi=np.empty((m,B,8,6));phi[...,:4]=loc
        phi[...,4]=((v@w)[:,:,None,:]*a).sum(-1)
        phi[...,5]=x*slopes[mi,i,sel[:m]][:,:,None]
        terms=phi*f[:,None,None,:]
        base=terms[...,:5].sum(-1)
        scores=base+terms[...,5]
        j=scores.argmax(-1)
        obs=pay[sl][i,j]
        g=step(g,phi[mi,i,j],obs,.8)
        data=(train[:,sl],a[i,j],obs,sel[:m],x[mi,i,j],obs-base[mi,i,j])
        if t:
            values=[np.where(keep.reshape((m,)+(1,)*(z.ndim-1)),old,z) for old,z in zip(pending,data)]
        else:
            values=[z.copy() for z in data]
            for z in values:z[keep]=0
        h,ports=batch(h,ports,*values)
        pending=data
        # One-decision interventions with issued fits, no teaching.
        mute=scores[0]-terms[0,:,:,1:4].sum(2)
        reading=readings[sl]@a.swapaxes(-1,-2)
        shift=(terms[0,:,:,:4].sum(-1)+f[0,4]*((lag@w[0])[:,None]*a).sum(-1)
               +f[0,5]*betas[-1,i,sel[-1],None]*reading[i,sel[-1]])
        force=base[0,:,None,:]+f[0,5]*slopes[0,:,:,None]*reading
        allscores=np.concatenate([scores,mute[None],shift[None],force.transpose(1,0,2)])
        log.append((sel,allscores.argmax(-1),allscores.max(-1)))
        if full:detail.append((allscores,betas))
    e,j,y=[np.concatenate(z,axis=1) for z in zip(*log)]
    logs=dict(port=e.astype('b'),choice=j.astype('b'),pred=y)
    details=tuple(np.concatenate(z,axis=1) for z in zip(*detail)) if full else ()
    return logs,np.stack(weights),details
