"""Rebuild responses with a separate factorization and replay the full paired interventions."""
from run import *


def check(a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-10)


class Reader:
    def __init__(self,d,n):
        self.gram=np.zeros((d+1,d+1))
        self.cross=np.zeros((d+1,n))
        self.w=np.zeros_like(self.cross)

    def __call__(self,x):
        return x@self.w[:-1]+self.w[-1]

    def update(self,x,y):
        design=np.column_stack([x,np.ones(len(x))])
        self.gram=.9*self.gram+design.T@design
        self.cross=.9*self.cross+design.T@y
        l=np.linalg.cholesky(self.gram+np.eye(len(self.gram)))
        self.w=np.linalg.solve(l.T,np.linalg.solve(l,self.cross))


def branches(w,state,action,rate,noise,meter):
    drive=action*rate
    level=state if w==0 else np.rint(state*6+6)
    values=[]
    for i in range(8):
        u=0 if i<3 else drive
        if w:
            a=noise[...,i,:]<.5-.045*(level-6)+.22*u
            level=(level+2*a-1).clip(0,12)
            values.append((level-6)/6)
        else:
            level=.84*level+.19*u+noise[...,i,:]
            values.append(level)
    # First three states may have fewer broadcast axes than the others.
    return values[-1],sum(values)/8+meter


def audit(seed,n,r):
    a=load(seed,n,r)
    order,vectors,axes,ids,u,g,eps,eta=inputs(seed,n,r)
    assert sorted(order.tolist())==list(range(P))
    for k,v in dict(seed=seed,order=order,vectors=vectors,axes=axes,ids=ids,cmd=u,goal=g).items():
        check(a[k],v)
    check(np.linalg.norm(vectors,axis=-1),1)
    check(np.linalg.norm(axes,axis=-1),1)
    assert bool(np.array_equal(vectors[0],vectors[1]))==(r=='Related')
    for w in range(2):
        f,o=map(set,ids[w])
        assert f==set(order[:16])|set(order[16+8*w:24+8*w])
        assert o==set(range(P))-f and not f&o and o<=set(ids[1-w,0])
    # The peer's private maps always use the preceding completed peer block.
    readers=[{k:Reader(d,n) for k,d in dict(base=n,own=P,ordinary=P,joint=2*n,
                       relay=n,passive=n,blind=0,latent=3).items()} for _ in range(2)]
    eye=np.eye(P)
    hist=np.zeros_like(a['y'])
    hist[:,1:]=a['y'][:,:-1]
    check(a['previous'],hist[:,TIMES])
    slopes=np.empty_like(a['act'],dtype=float)
    for t in range(0,D,B):
        j=slice(t,t+B)
        for w in range(2):
            m,h=readers[w],readers[1-w]
            b=m['base'](hist[w,j])
            check(a['base'][w,j],b)
            past=np.unique(ids[w,0,:t])
            for k in [1,0]:
                q=ids[w,k,j]
                x=eye[q]
                p=m['own'](x)
                y=h['own'](x)
                if len(past):
                    table=h['own'](eye[past])
                    index=np.linalg.norm(y[:,None,:]-table[None,:,:],axis=-1).argmin(1)
                    near=m['own'](eye[past[index]])
                else:near=np.zeros_like(y)
                features=dict(joint=np.column_stack([p,y]),relay=y,passive=h['ordinary'](x),
                              blind=np.empty((B,0)),latent=vectors[w,q])
                z={key:m[key](v) for key,v in features.items()}
                wrong=m['relay'](h['own'](np.roll(x,1,axis=1)))
                slopes[w,k,j]=np.stack([z['joint'],z['relay'],p,z['passive'],z['blind'],
                                       wrong,near,z['latent'],z['joint'],z['joint']],axis=1)
            target=a['y'][w,j]
            m['base'].update(hist[w,j],target)
            m['ordinary'].update(x,target)
            for key,inp in dict(features,own=x).items():m[key].update(inp,(target-b)*u[w,j])
    check(slopes[:,:,TIMES],a['slope'])
    base=a['base'][:,None,:,None]
    err=base-.7*g[:,None,:,None]
    cost=err**2
    # Idle wins ties, including zero slopes.
    act=np.argmin(np.stack([np.broadcast_to(cost,slopes.shape),(err+slopes)**2,(err-slopes)**2]),axis=0)
    act[act==2]=-1
    act[:,:,:,8]=0
    act[:,:,:,9]=u[:,None]
    np.testing.assert_array_equal(act,a['act'])
    pred=base+slopes*u[:,None,:,None]
    check(pred[:,:,TIMES],a['pred'])
    check((base+slopes*act)[:,:,TIMES],a['alt'])
    for w in range(2):
        rate=1.5*np.einsum('bti,ni->btn',vectors[w,ids[w]],axes[w])
        s=np.zeros((D+1,n))
        y=np.empty_like(a['y'][w])
        for t in range(D):
            s[t+1],y[t]=branches(w,s[t],u[w,t],rate[0,t],eps[w,t],eta[w,t])
        check(s[TIMES],a['state'][w])
        check(y,a['y'][w])
        _,out=branches(w,s[:-1,None],act[w],rate[:,:,None],eps[w,:,None],eta[w,:,None])
        check(out[0,:,9],y)
        check(out[:,TIMES],a['out'][w])
        check(a['forecast'][w],((out[:,:,9:]-pred[w])**2).mean(-1))
        check(a['cost'][w],((out-.7*g[w,:,None])**2).mean(-1))
    other=run(seed,n,r,True)
    assert np.any(other['ids']!=ids)
    for k in a:
        if k in ['ids','act','forecast','cost','pred','alt','out','slope']:
            check(a[k][:,0],other[k][:,0])
        else:check(a[k],other[k])


if __name__=='__main__':
    i=int(sys.argv[1])
    n,r=WIDTHS[i//2],REGIMES[i%2]
    for s in SEEDS:audit(s,n,r)
    print(n,r,'all 20 passed')
