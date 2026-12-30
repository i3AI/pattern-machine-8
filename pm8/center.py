"""One-shot inference from early measurements. Time is axis zero."""
import numpy as np
from pm8.affiliation import dot

def correction(h,r,prior):
    # Solve the two-dimensional normal equations, clipping only the result.
    u,v=h[...,0],h[...,1]
    a=.25+dot(u,u)
    b=dot(u,v)
    d=.25+dot(v,v)
    e=r-dot(h,prior[...,None,:])
    p,q=dot(u,e),dot(v,e)
    return (prior+np.stack([d*p-b*q,a*q-b*p],-1)/(a*d-b*b)[...,None]).clip(-2,2)


def past(v):
    # Batched equivalent of rolling a ring once per four completed ticks.
    a=np.r_[0.,np.cumsum(v.reshape(-1,4).sum(1))]
    t=np.arange(len(v))//4
    return a[t]-a[np.maximum(t-64,0)]


def slope(x,y):
    return (past(dot(x,y))/(.25+past(dot(x,x)))).clip(0,1)


def calibrate(p,s,h,r):
    gain=slope(p,s)
    f=gain[:,None]*p
    now=correction(h,r,np.zeros_like(p))
    blend=slope(f-now,s-now)
    return np.stack([gain,blend],axis=-1)


def estimates(p,weights,h,r,which):
    # Only Full and Live see the late readings.
    i=np.arange(len(p))
    early=h[i,which,None]
    obs=r[i,which,None]
    f=weights[:,:1]*p
    a=weights[:,1:]
    c=correction(early,obs,np.zeros_like(p))
    center=correction(early,obs,f)
    return np.stack([center,c,f,correction(early,obs,p),c+a*(f-c),(c+f).clip(-2,2),
                     correction(h,r,f),correction(h,r,np.zeros_like(p)),center,p,np.zeros_like(p)],1)


def apply(states,u,h,old_u,old_h):
    pred=u[:,:,None,:]+np.einsum('teki,tmi->temk',h,states)
    pred[:,:,8]=old_u+dot(old_h,states[:,None,None,0,:])
    return pred.astype('f')
