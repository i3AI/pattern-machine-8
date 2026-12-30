"""Recurrent completion for the Difference controller. Only physical evidence trains a fit."""
import numpy as np
from pm8.substitute import Bank
from pm8.movement import project

MODELS=['Return','Blend','Offset','Sensor','Last','Add','Current','Full','Idle']
K=len(MODELS)

def rows(a,b):
    return (a[...,None,:]@b)[...,0,:]

class Loop:
    def __init__(self,m,d):
        self.m,self.d=m,d
        self.delta=Bank(m*7,d,d)
        self.dense=Bank(m,d,d)
        self.reader=Bank(m*K,d,d)
        self.time=Bank(m*4*d,3,1)
        self.b=np.zeros((m,K,d,d))
        self.past=np.zeros((m,4,d,3))
        self.last=np.zeros((m,K,d))
        self.u=np.zeros_like(self.last)
        self.log=[]

    def combine(self,revised,z,f):
        revised[:,1]=.5*(z[:,1]+f[:,1])

    def issue(self,x,mask,goal,random,practice):
        m,d=self.m,self.d
        # Omitted readings have already been removed at the observation boundary.
        z=project(x,self.b)
        history=self.past
        q=self.time(history.reshape(-1,1,3)).reshape(m,4,d).clip(-4,4)
        f=np.zeros_like(z)
        f[:,:3]=q[:,:3]
        f[:,2]=np.roll(f[:,2],1,axis=-1)
        f[:,4]=self.last[:,4].clip(-4,4)
        f[:,5]=(self.last[:,5]+self.u[:,5]).clip(-4,4)
        visible=mask[:,None,:]
        complete=visible.all(-1,keepdims=True)
        sensor=np.where(mask,x[:,3],q[:,3])
        if not complete.all():
            revised=f+project(np.where(visible,x-rows(f,self.b),0),self.b)
            self.combine(revised,z,f)
            revised[:,3]=project(sensor,self.b[:,3])
            z[:,:7]=np.where(complete,z[:,:7],revised[:,:7].clip(-4,4))
        w=self.reader.w.reshape(m,K,d+1,d)
        p=rows(z,w[:,:,1:])+w[:,:,0]
        if practice:
            u=np.broadcast_to(random[:,None],z.shape)
        else:
            u=.45*project(goal[:,None]-p,w[:,:,1:]).clip(-1,1)
        value=z[:,:4].copy()
        value[:,3]=sensor
        motion=u[:,:4].copy()
        motion[:,3]=rows(u[:,3],self.b[:,3])
        self.past=np.stack([value,history[...,0],motion],axis=-1)
        self.log.append((x,u,z,history,value,complete[:,0,0]))
        self.last=z
        self.u=u
        return p,u,f,q[:,3],z

    def learn(self,following,y):
        m,d=self.m,self.d
        x,u,z,h,v,full=[np.stack(a,axis=1) for a in zip(*self.log)]
        self.log.clear()
        n=x.shape[1]
        def pack(a):return a.swapaxes(1,2).reshape(-1,n,d)
        if y is not None:
            teach=pack(y).copy()
            teach[K-1::K]=0
            self.reader.observe(pack(z),teach)
        delta=np.diff(x,axis=1,append=following[:,None])
        pairs=full & np.column_stack((full[:,1:],np.ones(m,bool)))
        def valid(a):
            good=a[:,:,:7][pairs].reshape(m,-1,7,d)
            return good.swapaxes(1,2).reshape(m*7,-1,d)
        self.delta.observe(valid(u),valid(delta))
        self.dense.observe(u[:,:,7],delta[:,:,7])
        self.b[:,:7]=self.delta.w[:,1:].reshape(m,7,d,d)
        self.b[:,7]=self.dense.w[:,1:]
        triples=full[:,2:] & full[:,1:-1] & full[:,:-2]
        # The number of valid triples can differ at a block boundary.
        # Remove invalid rows including their intercept before updating moments.
        features=np.concatenate((np.ones_like(h[:,2:,:,:,:1]),h[:,2:]),axis=-1)
        features*=triples[:,:,None,None,None]
        design=features.transpose(0,2,3,1,4).reshape(-1,n-2,4)
        target=v[:,2:].transpose(0,2,3,1).reshape(-1,n-2,1)
        fit=self.time
        fit.stats=.9*fit.stats+design.swapaxes(1,2)@np.concatenate((design,target),axis=2)
        fit.w=np.linalg.solve(fit.stats[:,:,:4]+np.eye(4),fit.stats[:,:,4:])
