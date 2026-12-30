"""Predict a local action model from the other units' latest delivered fits."""
import numpy as np
from pm8.consumers import Consumer,products
from pm8.substitute import Bank

def recent(x,a,y):
    fit=Bank(len(x),4,1)
    fit.observe(products(x,a),y)
    return fit.w[:,1:,0]

def fit(x,y):
    model=Bank(len(x),x.shape[-1],4)
    model.observe(x,y)
    return model

def predict(fast,persistent,raw,pairs,signs,freeze):
    # Fast and raw are indexed by origin. Persistent is indexed by use.
    s,t,u,_=fast.shape;n=u-1
    train=slice(2,freeze-2);test=slice(freeze,t)
    def lag(x,d=2):return np.roll(x,d,axis=1)
    x=lag(fast[:,:,:n]);y=fast[:,train,-1]
    def dense(v):return v.reshape(s,t,-1)
    model=fit(dense(x)[:,train],y)
    def apply(v):return model(v.reshape(s,t-freeze,-1))
    out={'Joint':apply(x[:,test])}
    for name,v in [('State',persistent[:,:,:n]),('Pool',x.mean(2)),('Raw',lag(raw)),('Given',signs[:,:,:2])]:
        a=dense(v)
        out[name]=fit(a[:,train],y)(a[:,test])
    v=x.transpose(0,2,1,3).reshape(s*n,t,4)
    one=fit(v[:,train],np.repeat(y,n,axis=0))
    err=((one(v[:,train])-np.repeat(y,n,axis=0))**2).mean((1,2)).reshape(s,n)
    best=err.argmin(1)
    out['One']=one(v[:,test]).reshape(s,n,t-freeze,4)[np.arange(s),best]
    out['Stale']=apply(lag(x,16)[:,test])
    out['Off']=apply(np.roll(x[:,test],1,axis=2))
    out['Private']=out['Idle']=persistent[:,freeze:freeze+1,-1].repeat(t-freeze,axis=1)
    mean=x[:,train].mean(1,keepdims=True)
    for i,key in enumerate(['DropA','DropB','DropOther']):
        out[key]=apply(np.where((pairs==i)[:,None,:,None],mean,x[:,test]))
    return out,model.w,err,best
