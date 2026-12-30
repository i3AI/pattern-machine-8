import json
from score import interval
from run import *


def terms(a):
    d=inputs(a).transpose(0,3,1,2)
    win=np.lib.stride_tricks.sliding_window_view(d,4,axis=-1)[...,:121,:]
    x=np.concatenate([np.ones((*win.shape[:-1],1)),win],axis=-1)
    c=a['links'][:,:,:,0]
    peer=win[np.arange(2)[:,None,None,None],c,np.arange(T)[None,None,:,None]]
    w=a['coeff'][...,5:].reshape(2,12,T,3,9)
    base=np.einsum('...ij,...j->...i',x,a['coeff'][...,:5])
    effect=np.einsum('...ij,...kj->...ki',x,w[...,:5])+np.einsum('...kij,...kj->...ki',peer,w[...,5:])
    np.testing.assert_allclose(base+effect.sum(-2),a['pred'][:,:,:,0],atol=5e-7)
    return base,effect,d[...,7:]


def decompose(a):
    base,e,y=terms(a)
    err=base+e.sum(-2)-y
    loss=(err**2).mean(-1)
    reduced=((err[...,None,:]-e)**2).mean(-1)
    q=np.arange(128)
    early=((q>=32)&(q<36))|((q>=96)&(q<100))
    out={}
    for name,mask in [('all',q>=0),('switch',early),('rest',~early)]:
        den=((base-y)[:,:,mask]**2).mean((1,2,3))
        out[name]=np.column_stack([1-loss[:,:,mask].mean((1,2))/den,
              1-reduced[:,:,mask].mean((1,2))/den[:,None]])
    return out


if __name__=='__main__':
    report={}
    for case in CASES:
        items=[decompose(load(s,case)) for s in SEEDS]
        r=report[case]={}
        for key in items[0]:
            vals=np.stack([a[key] for a in items])
            r[key]=dict(mean=vals.mean(0).tolist(),per_seed=vals.tolist(),
                        effect=[[interval(x) for x in (u[:,1:]-u[:,:1]).T] for u in vals.transpose(1,0,2)])
            print(case,key,np.round(vals.mean(0),5),r[key]['effect'][0][2])
    (BASE/'diagnostic.json').write_text(json.dumps(report,allow_nan=False,indent=1)+'\n')
