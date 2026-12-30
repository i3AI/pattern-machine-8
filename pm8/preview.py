"""Rank short, causal peer previews using the subsequent gain on a local trial."""
import numpy as np
from pm8.referral import skip


def sample(own,kept,ranks):
    banned=np.column_stack([own,kept])
    for rank in ranks.T:
        banned=np.column_stack([banned,skip(rank,banned)])
    return banned[:,3:]


def describe(x,z):
    """x [receiver,time], z [receiver,candidate,time]. Positive lags: peer leads."""
    values=[]
    for lag in range(-4,5):
        a=x[:,None,max(0,lag):x.shape[-1]+min(0,lag)]
        b=z[:,:,max(0,-lag):z.shape[-1]-max(0,lag)]
        a=a-a.mean(-1,keepdims=True)
        b=b-b.mean(-1,keepdims=True)
        norm=np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
        values.append(np.divide((a*b).sum(-1),norm,out=np.zeros_like(norm),where=norm>0))
    r=np.stack(values,-1)
    return np.concatenate([r,np.abs(r)],-1)


def select(method,features,offers,position,history,weights):
    i=np.arange(len(offers))[:,None]
    if method=='Draw':return np.zeros(len(offers),int)
    if method=='History':return history[i,offers].argmax(1)
    if method=='Group':return (position[:,1:]//12==position[:,:1]//12).argmax(1)
    if method=='Similar':return features[:,:,9:].max(-1).argmax(1)
    if method not in ('Live','Fresh','Inherit','Across'):raise ValueError(method)
    return (features@weights[...,None])[...,0].argmax(1)
