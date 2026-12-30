"""Find a mutually useful rotation from local counterfactual forecast errors."""
import numpy as np
from pm8.contact import predict


def preceding(v):
    return np.lib.stride_tricks.sliding_window_view(v,4,axis=1)[:,:121]


def interpret(v,mapping,reverse=False):
    partner,c,s=mapping
    return c[:,None]*v+(-s if reverse else s)[:,None]*v[partner]


def identity(n):
    return np.arange(n),np.ones(n),np.zeros(n)


def terms(a,b,h):
    # Contributions from the original and proposed input, plus the fixed residual.
    dot=lambda x,y:np.einsum('...t,...t->...',x,y)
    return np.stack(np.broadcast_arrays(dot(a,a),dot(a,b),dot(b,b),dot(a,h),dot(b,h),dot(h,h)),axis=-1)


def evidence(v,addr,weights,offers,own):
    p,d,r=weights
    u=p+(d[:,:,:5]*r[:,:,None]).sum(1)
    f=d[:,:,5:]*r[:,:,None]
    x=preceding(v[:,:32])[:,:25]
    y=v[:,7:32]
    a=(x@u[:,1:,None])[...,0]-y
    edge=(x[addr]@f[...,None])[...,0]
    residual=u[:,:1]+a+edge.sum(1)
    b=(x[offers]@u[:,None,1:,None])[...,0]-y[offers]
    g=terms(a[:,None],b,(residual-a)[:,None])
    if not own:
        # Each listener returns 25 offsets and its four filter coefficients.
        # Compute all incoming terms at the source.
        bx=(x[offers[addr]]@f[:,:,None,:,None])[...,0]
        messages=terms(edge[:,:,None],bx,(residual[:,None]-edge)[:,:,None])
        np.add.at(g,addr,messages)
    return g


def choose(v,addr,weights,probes,old,mode,excluded):
    i=np.arange(len(v))
    options=probes if mode=='Known' else np.column_stack([probes,old[0]])
    g=evidence(v,addr,weights,options,mode=='Own')
    # The fourth slot, if valid, is a mutual incumbent. Every offered slot is symmetric.
    h=g+g[options,np.arange(options.shape[1])]*np.array([1,-1,1,1,-1,1])
    a,b,d,e,f,z=np.moveaxis(h,-1,0)
    c=(1-e)*(1+d)+b*f
    s=-(1+a)*f-b*(1-e)
    length=np.hypot(c,s)
    c=np.divide(c,length,out=np.ones_like(c),where=length>0)
    s=np.divide(s,length,out=np.zeros_like(s),where=length>0)
    base=a+2*e+z
    cost=a*c*c+2*b*c*s+d*s*s+2*e*c+2*f*s+z
    gains=np.divide(base-cost,base,out=np.zeros_like(base),where=base>0)
    gains[options==i[:,None]]=0
    if mode=='Veto':gains[options==excluded[:,None]]=0
    slot=gains.argmax(1)
    winner=np.where(gains[i,slot]>.5,options[i,slot],i)
    ok=(winner!=i)&(winner[winner]==i)
    return (np.where(ok,winner,i),np.where(ok,c[i,slot],1.),np.where(ok,s[i,slot],0.)),gains


def forecast(v,addr,weights,old,new):
    p,d,r=weights
    past,final=interpret(v,old),interpret(v,new)
    z=preceding(final)
    used=z.copy()
    used[:,:29]=preceding(past)[:,:29]
    x=np.concatenate([np.ones((*used.shape[:2],1)),used],2)
    local,corr=predict(x,used[addr],p,d)
    pred=local+(corr.swapaxes(1,2)@r[...,None])[...,0]
    out=interpret(pred,new,True)
    out[:,:29]=interpret(pred[:,:29],old,True)
    y=final[:,7:]
    target=y.copy()
    target[:,:29]=past[:,7:36]
    x[:,:29,1:]=z[:,:29]
    return out,target-local,corr,x,z[addr],y
