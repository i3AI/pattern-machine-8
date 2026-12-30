"""Communication check. Reverse path carries a residual and one scalar."""
from run import *
from pm8.hold import LocalReturn
def check(seeds):
    rows=[load(s) for s in seeds]
    data=[generate(s,k) for s in seeds for k in range(2)]
    stack=lambda k:np.concatenate([r[k] for r in rows])
    n=len(data)
    low,high=LocalReturn(n),LocalReturn(n)
    w,gs,p=stack('w')[:,:,:,1],stack('gate')[:,:,:,:,1],stack('pred')[:,:,:,1]
    d=(1+np.arange(n)%2)[:,None]
    sizes=stack('count')
    pos=np.cumsum([0]+[len(r['v']) for r in data[:-1]])
    xs=np.stack([r['xs'] for r in data])
    x=np.concatenate([r['xf'] for r in data])
    v=np.concatenate([r['v'] for r in data])
    y=stack('y')
    errors=np.zeros(3)
    for t in range(D):
        diff=np.abs(w[:,t]-np.stack([low.w,high.w],1)).max()
        for j in range(sizes[:,t].max()):
            mask=sizes[:,t]>j
            address=np.minimum(pos,len(v)-1)
            a=low.arrive(x[address],np.repeat(v[address,None],2,axis=1),mask)
            if j==0:q=a
            else:q[mask]=a[mask]
            pos+=mask
        g=high.arrive(xs[:,t],low.h,np.ones(n))
        errors=np.maximum(errors,[diff,np.abs(gs[:,:,t]-np.stack([q,g],2)).max(),np.abs(high.h-p[:,:,t]).max()])
        residual=y[:,t]-high.h[:,0]
        high.teach(residual,d)
        low.teach(residual,d,g[:,0])
    assert max(errors)<1e-9
    return errors
if __name__=='__main__':
    errors=check(SEEDS)
    import json
    (BASE/'equivalence.json').write_text(json.dumps(dict(zip(['weights','fractions','forecasts'],errors))))
    print('max deviations',errors)
