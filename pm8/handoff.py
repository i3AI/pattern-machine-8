"""A pair of predictive units sharing a slower observation of their own transitions."""
import numpy as np
from pm8.synergy import choose,rows,project,Bank

NAMES=['Peer','Local','Reverse','Passive','Global','Known','Idle']
M=len(NAMES)

def calibrate(x,y,u):
    m,_,p=x.shape
    directions=[choose(v[:768],np.diff(a[:769],axis=0))[0] for a,v in zip(x,u)]
    d=max(1,max(q.shape[1] for q in directions))
    basis=np.zeros((m,p,d))
    for i,q in enumerate(directions):basis[i,:,:q.shape[1]]=q
    effect=Bank(m,d,p)
    reader=Bank(m,d,8)
    for t in range(768,1536,32):
        j=slice(t,t+32)
        code=x[:,j]@effect.w[:,1:].swapaxes(-1,-2)
        reader.observe(code,y[:,j])
        effect.observe(u[:,j]@basis,x[:,t+1:t+33]-x[:,j])
    return basis,effect.w[:,1:],reader.w

def channel(a):
    m,n,p=a.shape
    center=a.mean(1)
    x=a-center[:,None]
    cov=x[::2].swapaxes(1,2)@x[1::2]/n
    left,_,right=np.linalg.svd(cov,full_matrices=False)
    axis=np.empty((m,p));axis[::2]=left[:,:,0];axis[1::2]=right[:,0]
    sd=np.maximum(1e-6,(x@axis[...,None]).std(axis=1))
    return axis/sd,-(axis*center).sum(1,keepdims=True)/sd

def fit_channels(c,v):
    m,n,d=v.shape
    active=(v[:,:,:,None]*np.diff(c,axis=1)[:,:,None,:]).reshape(m,n//8,8,d*d).mean(2)
    passive=c[:,1:].reshape(m,n//8,8,d).mean(2)
    return channel(active),channel(passive)

def messages(active,passive,channels):
    def encode(a,pair):
        w,b=pair
        return ((a@w[...,None])[...,0]+b).clip(-2,2)
    return encode(active,channels[0]),encode(passive,channels[1])

def route(latest,source,sign):
    m=len(latest)
    a,b=latest[...,0],latest[...,1]
    peer=np.arange(m)^1
    result=a.copy()
    result[:,0]=np.where(source,a[peer,0],a[:,0])
    result[:,2]=np.where(source,-a[peer,2],a[:,2])
    result[:,3]=np.where(source,b[peer,3],b[:,3])
    result[:,4]=result[:,6]=0
    result[:,5]=sign
    return result

def decide(w,basis,reader,now,old,goal,signal):
    d=now.shape[-1]
    idle=w[...,0,:]+rows(np.concatenate((now,old),axis=-1),w[...,1:1+2*d,:])
    effect=w[...,1+2*d:1+3*d,:]+signal[...,None,None]*w[...,1+3*d:,:]
    delta=goal-(rows(idle,reader[...,1:,:])+reader[...,0,:])
    cmd=project(project(project(delta,reader[...,1:,:]),effect),basis)
    cmd*=.45/np.maximum(1,np.linalg.norm(cmd,axis=-1,keepdims=True)/np.sqrt(8))
    return cmd,idle,effect
