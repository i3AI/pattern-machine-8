"""Steerable sampling using a forecast of the effect of an innovation."""
import hashlib
import numpy as np
from pm8.contact import fit

B=64
NAMES='Joint Random Energy Constant Late Direct Replay Before'.split()
def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:h.update(np.ascontiguousarray(a))
    return h.digest()

def learn(g,idx,x,y):
    """One observed output per example. Preserve other outputs' private fits."""
    g*=.97
    t=np.concatenate([x,y[:,:,None]],axis=2)
    for k in range(B):
        g[np.arange(len(g)),idx[:,k]]+=t[:,k,:,None]*t[:,k,None,:]

def predict(anchor,ref,options,explore,sample,solo=False):
    # sample(t, position) supplies the chosen number and nothing else.
    n,L=anchor.shape
    m=1 if solo else 5
    r=n*m;row=np.arange(r);who=row//m;kind=row%m
    G=np.zeros((r,8,34,34))
    H=np.zeros((r,8,5,5));C=np.zeros((r,64,5,5))
    F=np.zeros((2*n,8,42,42))
    q=np.zeros((r,24));last=np.zeros((r,8))
    z=np.zeros((n,257,4));z[:,:,0]=1.
    prev=np.zeros(n)
    record=dict(choice=np.empty((n,L,m),np.int8),forecast=np.empty((n,L,1 if solo else 8,8),np.float32))
    if not solo:
        record.update(bid=np.empty((n,L,m,8),np.float32),gain=np.empty((n,L,8,8),np.float32))
    trail=[]
    for start in range(0,L,B):
        w=fit(G);v=fit(H);s=fit(C).reshape(r,8,8,4)
        if not solo:f=fit(F)
        trail.append(digest(G,H,C,F,q,last,z,prev))
        X=np.ones((r,B,33));Z=np.empty((r,B,4))
        A=np.zeros((r,B,8));E=np.empty((r,B));P=np.empty((r,B,8))
        J=np.empty((r,B),int)
        for k in range(B):
            t=start+k
            x=X[:,k];x[:,1:25]=q;x[:,25:]=0
            x[row,25+anchor[who,t]]=ref[who,t]
            prior=np.einsum('rij,rj->ri',w,x).clip(-1,1)
            P[:,k]=prior
            a=ref[:,t]
            z[:,t%257,1:]=(31*z[:,(t-1)%257,1:]+np.stack([a,a*a,a*prev],1))/32
            prev=a
            b=Z[:,k]
            b[:]=z[who,t%257];b[kind==3,1:]=0
            b[kind==4]=z[who[kind==4],(t-256)%257]
            power=np.einsum('rij,rj->ri',v,b).clip(0,4)
            slope=np.einsum('rijk,rk->rij',s,b)
            score=power*(slope*slope).mean(-1)
            score[kind==2]=power[kind==2]
            opt=options[who,t]
            win=score[row[:,None],opt].argmax(1)
            j=opt[row,np.where(explore[who,t]|(kind==1),0,win)]
            y=sample(t,j.reshape(n,m)).reshape(r)
            A[row,k,j]=y
            e=y-last[row,j]
            last=(prior+e[:,None]*slope[row,j]).clip(-1,1)
            q=np.concatenate([x[:,25:]+A[:,k],q[:,:16]],1)
            E[:,k]=e;J[:,k]=j
            record['choice'][:,t]=j.reshape(n,m)
            record['forecast'][:,t,:m]=last.reshape(n,m,8)
            if not solo:
                record['gain'][:,t]=slope[::m]
                record['bid'][:,t]=score.reshape(n,m,8)
                record['forecast'][:,t,7]=prior[::m]
        if not solo:
            paths=np.r_[np.arange(1,r,m),np.arange(0,r,m)]
            flat=np.concatenate([X[paths],A[paths]],2)
            res=np.einsum('nti,noi->nto',flat,f).clip(-1,1)
            record['forecast'][:,start:start+B,5:7]=np.stack(np.split(res,2),axis=2)
        if start+B<L:
            sl=slice(start+1,start+B+1)
            idx=anchor[who,sl].astype(int)
            y=ref[who,sl]
            err=y-np.take_along_axis(P,idx[:,:,None],axis=2)[:,:,0]
            learn(G,idx,X,y)
            learn(H,J,Z,E*E)
            learn(C,J*8+idx,Z*E[:,:,None],err)
            if not solo:learn(F,idx[paths],flat,y[paths])
    record['trace']=np.array(trail,dtype='V32')
    assert all(np.isfinite(v).all() for k,v in record.items() if k!='trace')
    return record
