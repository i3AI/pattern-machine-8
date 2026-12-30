"""Two local horizons of prediction from a motor response."""
import numpy as np
from pm8.contact import fit

def assign(q,adaptive=True):
    centers=q[:36].copy()
    labels=np.arange(len(q))
    for i in range(36,len(q)):
        j=(centers@q[i]).argmax()
        labels[i]=j
        if adaptive:
            centers[j]=.95*centers[j]+.05*q[i]
            centers[j]/=np.linalg.norm(centers[j])
    return labels

def step(g,x,y,rate):
    z=np.concatenate((x,y[...,None]),axis=-1)
    return rate*g+z.swapaxes(-1,-2)@z

def readout(cue,mem,sim,opts,upper):
    # method x time x action x coefficient
    upper_dot=(upper@opts.swapaxes(1,2)).transpose(1,0,2)
    m=(mem[:,None]*opts).sum(-1)
    base=np.stack([(cue[:,None]*opts).sum(-1),m,m*sim[:,None],m*sim[:,None]**2],-1)
    phi=np.concatenate([np.broadcast_to(base,(len(upper_dot),*base.shape)),upper_dot[...,None]],-1)
    phi[[4,5,7],:,:,1:4]=0
    return phi

def simulate(q,labels,cue,mem,sim,opts,pay):
    # First two slow learners have dense inputs. Four others have one-hot inputs.
    n=len(q);b=64
    assert n%b==0 and labels.shape==(n,4)
    g=np.zeros((8,6,6));dense=np.zeros((2,289,289));sparse=np.zeros((4,36,9,9))
    logs=[];out=[]
    for t in range(0,n,b):
        h=slice(t,t+b)
        f=fit(g)
        w=np.concatenate((fit(dense).reshape(2,36,8),fit(sparse)))[[0,2,3,4,1,5]]
        if t==n//3:old=f[:2].copy();older=w[:2].copy()
        if t<n//3:old=np.zeros((2,5));older=np.zeros((2,36,8))
        logs.append((f,w))
        a=np.zeros((b,12,8))
        a[:,[0,4]]=np.einsum('bi,mij->bmj',q[h],w[[0,4]])
        k=[1,2,3,5]
        a[:,k]=w[k,labels[h]]
        if t:
            a[:,8]=q[t-b:t]@w[0]
            a[:,9]=w[1,labels[t-b:t,0]]
        a[:,10]=q[h]@older[0];a[:,11]=older[1,labels[h,0]]
        phi=readout(cue[h],mem[h],sim[h],opts[h],a)
        coeff=np.concatenate((f,f[:2],old))
        pred=(phi*coeff[:,None,None,:]).sum(-1)
        j=pred.argmax(2)
        obs=pay[h][np.arange(b),j]
        out.append((j.T,pred.max(2).T,obs.T))
        g=step(g,phi[np.arange(8)[:,None],np.arange(b),j[:8]],obs[:8],.8)
        action=opts[h][np.arange(b),j[:6]]
        x=(q[None,h,:,None]*action[[0,4],:,None,:]).reshape(2,b,288)
        dense=step(dense,x,obs[[0,4]],.98)
        z=np.concatenate((action[k],obs[k,:,None]),2)
        sparse*=.98
        np.add.at(sparse,(np.arange(4)[:,None],labels[h].T),z[...,None]*z[:,:,None,:])
    f,w=map(np.stack,zip(*logs))
    j,p,o=map(np.concatenate,zip(*out))
    return dict(fast=f,slow=w,choice=j.astype('b'),pred=p,reward=o)
