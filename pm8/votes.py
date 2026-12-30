"""Covariance-weighted, bounded local evidence pooling. No source identities."""
import numpy as np
from .unit import bias,ridge,taps
from .evidence import align,recent


def simple_weights(cov):
    # Active-set simplex quadratic minimization. Reintroduce a zero coordinate
    # if its marginal cost falls below that of the active set.
    n=len(cov)
    w=np.ones(n)/n
    active=np.ones(n,dtype=bool)
    for _ in range(10*n):
        v=np.zeros(n)
        v[active]=np.linalg.solve(cov[np.ix_(active,active)],np.ones(active.sum()))
        v/=v.sum()
        if v.min() < -1e-10:
            neg=v<0
            w+=np.min(w[neg]/(w[neg]-v[neg]))*(v-w)
            active[(w<1e-10)&neg]=False
            w[~active]=0
            continue
        w=np.maximum(v,0.)
        gradient=cov@w
        if gradient.min()>=w@gradient-1e-10:
            return w/w.sum()
        active[gradient.argmin()]=True
    raise RuntimeError('Simplex solver did not converge')


def discrepancies(x):
    pairs=np.triu_indices(x.shape[1],1)
    return recent(((x[:,pairs[0]]-x[:,pairs[1]])**2).sum(-1))


class Council:
    def __init__(self,x,fit,cal):
        n=x.shape[1]
        self.maps=[np.eye(x.shape[2]+1)[:,:-1]]
        self.maps.extend(ridge(bias(x[fit,k]),x[fit,0]) for k in range(1,n))
        a,b=align(x[fit],self.maps),align(x[cal],self.maps)
        def history(arr):
            return bias(np.vstack([taps(v,np.arange(5,len(v)-1)) for v in arr.transpose(1,0,2)]))
        predict=ridge(history(a),a[6:].transpose(1,0,2).reshape(-1,a.shape[-1]))
        actual=b[6:].transpose(1,0,2)
        error=(actual-(history(b)@predict).reshape(actual.shape)).reshape(n,-1)
        error-=error.mean(1,keepdims=True)
        self.cov=error@error.T/error.shape[1]
        self.weight=simple_weights(self.cov+np.eye(n)*.001*np.trace(self.cov)/n)
        self.limit=np.quantile(discrepancies(b),.99,axis=0)

    def prepare(self,x,y):
        x=align(x,self.maps)
        n=x.shape[1]
        i,j=np.triu_indices(n,1)
        agree=np.ones((len(x)-5,n,n),dtype=bool)
        agree[:,i,j]=agree[:,j,i]=discrepancies(x)<=self.limit
        return agree,align(y[5:],self.maps)

    @staticmethod
    def pool(agree,y,weight,vote):
        keep=(agree@weight>.5) if vote else np.ones(y.shape[:2],dtype=bool)
        weights=keep*weight
        fallback=weights.sum(1)<1e-10
        weights[fallback]=weight
        weights/=weights.sum(1,keepdims=True)
        return np.einsum('ti,tij->tj',weights,y),weights,fallback
