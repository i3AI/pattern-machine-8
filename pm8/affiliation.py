"""Reciprocal pooling in a bounded shared space. Each row is one independent life."""
import numpy as np


def dot(a,b):
    return np.einsum('...i,...i->...',a,b)


def update(w,x,e,rate=.16):
    return (w+(rate*e/(1+dot(x,x)))[...,None]*x).clip(-2,2)


def sensitivity(w,x):
    return np.einsum('...ij,...j->...i',w,x)


def infer(h,r):
    # Sum just five statistics. The two-dimensional solve is positive definite.
    u,v=h[...,0],h[...,1]
    a=.25+dot(u,u)
    b=dot(u,v)
    d=.25+dot(v,v)
    p,q=dot(u,r),dot(v,r)
    det=a*d-b*b
    return np.stack([(d*p-b*q)/det,(a*q-b*p)/det],-1).clip(-2,2)


def outer(s,x):
    return (s[...,None,:,None]*x[...,None,:]).reshape(*x.shape[:-1],4)


class Population:
    def __init__(self,w):
        self.w=w.copy()
        self.base=np.zeros_like(w[...,0,:])
        self.group=w[...,0,:].copy()
        self.sketch=np.zeros_like(w)
        self.old=None

    def snapshot(self):
        return np.concatenate([m.reshape(len(m),-1) for m in (self.base,self.w,self.group,self.sketch)],axis=1)

    def capture(self):
        self.old=self.base[:,0].copy(),self.w[:,0].copy()

    def codes(self,x,y):
        r=y-dot(self.base,x)
        return infer(sensitivity(self.w,x),r),np.einsum('ngki,ngk->ngi',x,r)*.5

    def predict(self,x,y,src,dst,s,mix,late,labels):
        # No recipient outcome used. Labels enter only the Grouped comparator.
        i=np.arange(len(x))[:,None]
        f=x[i,dst]
        u=dot(self.base[i,dst],f)
        h=sensitivity(self.w[i,dst],f)
        live=s[i,src]
        two=u+dot(h,live[:,:,None])
        old=two.copy()
        if self.old is not None:
            v=dot(self.old[0][:,None],f)+dot(sensitivity(self.old[1][:,None],f),live[:,:,None])
            old=np.where((dst==0)[...,None],v,old)
        delayed=u+dot(h,late[i,src][:,:,None])
        sketch=u+dot(sensitivity(self.sketch[i,dst],f),mix[i,src][:,:,None])
        # Privileged comparator partitions the donors by the recipient's label.
        z=dot(self.group,x)
        r=y-dot(self.base,x)
        num=z*r
        denom=z*z
        parts=[]
        for c in (0,1):
            part=(labels==c)
            parts.append(((num*part).sum(2)/(.25+(denom*part).sum(2))).clip(-2,2))
        coeff=np.where(labels[i,dst]==0,parts[0][i,src,None],parts[1][i,src,None])
        grouped=u+z[i,dst]*coeff
        return np.stack([two,old,delayed,sketch,grouped,u],axis=2),coeff[:,0]

    def learn(self,x,y,src,dst,p,s,mix,coeff):
        i=np.arange(len(x))
        f=x[i,dst]
        t=y[i,dst]
        for bank,code,j in [(self.w,s,0),(self.sketch,mix,3)]:
            w=bank[i,dst].reshape(len(i),4,4)
            bank[i,dst]=update(w,outer(code[i,src],f),t-p[:,j]).reshape(len(i),4,2,2)
        self.group[i,dst]=update(self.group[i,dst],coeff[...,None]*f,t-p[:,4])
        for g in (src,dst):
            self.base[i,g]=update(self.base[i,g],x[i,g],y[i,g]-dot(self.base[i,g],x[i,g]),.02)
