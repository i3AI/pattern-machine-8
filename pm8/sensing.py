"""Use a predicted change in action value to select and read a measurement."""
import numpy as np
from pm8.contact import fit
from pm8.transfer import step
NAMES='Dual Random Reward Bare Forget Told Flat Delay Reverse Uniform Silence'.split()
B=64
def simulate(q,cue,mem,sim,opt,pay,readings,truth,explore,draw):
    g=np.zeros((6,7,7));h=np.zeros((6,289,289))
    ports=np.zeros((5,4,37,37)) # Dual, Random, Reward, Forget, reward bids
    joint=np.zeros((437,437))
    models=np.array([0,1,2,4]);i=np.arange(B)
    log=[];weights=[]
    for t in range(0,len(q),B):
        sl=slice(t,t+B);a=opt[sl];r=q[sl];y=pay[sl]
        f=fit(g);w=fit(h).reshape(6,36,8);p=fit(ports);v=fit(joint)
        weights.append(np.concatenate([u.ravel() for u in (f,w,p,v)]))
        slope=np.zeros((7,B,4))
        links=r@p.swapaxes(1,2)
        slope[models]=links[:4];slope[5]=truth[sl]
        slope[6]=r@v[292:].reshape(4,36).T
        bid=np.abs(slope);bid[2]=links[4]
        def pick(bids):
            return np.where(explore[sl],draw[sl],bids.argmax(-1))
        sel=pick(bid);sel[1]=draw[sl];sel[3]=-1;sel[5]=bid[5].argmax(1)
        # Only gather information at chosen ports. Bare's extra input is zero.
        reading=np.zeros((7,B,8));u=[0,1,2,4,5,6]
        reading[u]=readings[sl][i,sel[u]]
        x=(a[None]*reading[:,:,None,:]).sum(-1)
        beta=slope[np.arange(7)[:,None],i,sel]
        dot=lambda data:(a*data[:,None]).sum(-1)
        m=dot(mem[sl]);s=sim[sl,None]
        loc=np.stack([dot(cue[sl]),m,m*s,m*s*s],-1)
        features=np.empty((6,B,8,6));features[...,:4]=loc
        features[4,:,:,1:4]=0
        features[...,4]=((r@w)[:,:,None,:]*a).sum(-1)
        features[...,5]=x[:6]*beta[:6,:,None]
        terms=features*f[:,None,None,:]
        base=terms[...,:5].sum(-1)
        flat=loc@v[:4]+((r@v[4:292].reshape(36,8))[:,None]*a).sum(-1)+x[6]*beta[6,:,None]
        scores=np.concatenate([base+terms[...,5],flat[None]])
        choice=scores.argmax(-1)
        obs=y[i,choice]
        # All updating paths use only these gathered outcomes.
        action=a[i,choice]
        obsphi=features[np.arange(6)[:,None],i,choice[:6]]
        g=step(g,obsphi,obs[:6],.8)
        qa=(r[None,:,:,None]*action[:,:,None,:]).reshape(7,B,288)
        h=step(h,qa[:6],obs[:6],.98)
        residual=obs[:6]-base[np.arange(6)[:,None],i,choice[:6]]
        rx=r*x[np.arange(7)[:,None],i,choice][...,None]
        inp=np.concatenate([rx[models],r[None]])
        out=np.vstack([residual[models],obs[2]])
        active=sel[[0,1,2,4,2],:,None]==np.arange(4)
        ports=step(ports,active.transpose(0,2,1)[...,None]*inp[:,None],active.transpose(0,2,1)*out[:,None],.98)
        fill=np.zeros((B,4,36));fill[i,sel[6]]=rx[6]
        joint=step(joint,np.column_stack([loc[i,choice[6]],qa[6],fill.reshape(B,-1)]),obs[6],.98)
        # Evaluation-only branches, using pre-update weights.
        lag=pick(abs(q[t-B:t]@p[0].T) if t else np.zeros((B,4)))
        allx=readings[sl]@a.swapaxes(1,2)
        allscores=base[0,:,None]+f[0,5]*slope[0,:,:,None]*allx
        extra=np.stack([allscores[i,lag],base[0]-terms[0,:,:,5],scores[0]-terms[0,:,:,1:4].sum(-1)])
        alt=extra.argmax(-1);allj=allscores.argmax(-1)
        j=np.concatenate([choice,alt,allj.T])
        pred=np.concatenate([scores.max(-1),extra.max(-1),allscores.max(-1).T])
        log.append((np.vstack([sel,lag]),j,pred))
    sel,j,pred=[np.concatenate(a,axis=1) for a in zip(*log)]
    return dict(port=sel.astype('b'),choice=j.astype('b'),pred=pred,weights=np.stack(weights))
