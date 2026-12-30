from score import *
def parts(op):
    return op[...,:162].reshape(*op.shape[:-1],2,9,9),op[...,162],op[...,163]
def fwd(op,h,x):
    # Batched independent implementation, with an optional alternative leading batch.
    q,a,b=parts(op)
    n=len(q)
    seq=[]
    for t in range(64):
        inp=np.roll(h,1,axis=1)
        inp[:,:,0]=x[:,t]
        mat=q[np.arange(n)[:,None],np.arange(16),(inp[:,:,0]>=0).astype(int)]
        h=np.einsum('nyij,nyj->nyi',mat,inp)
        p=h[:,:,0]*a+b
        seq.append((inp,h,p))
    return tuple(np.stack(v,axis=1) for v in zip(*seq))
def grad(op,h,x):
    q,a,b=parts(op)
    inp,v,p=fwd(op,h,x)
    err=x[:,1:]-p
    r=np.zeros_like(v)
    e=np.zeros_like(h)
    for t in range(63,-1,-1):
        e[:,:,0]=a*err[:,t]
        r[:,t]=e
        mat=q[np.arange(len(q))[:,None],np.arange(16),(inp[:,t,:,0]>=0).astype(int)]
        e=np.roll(np.einsum('nyij,nyi->nyj',mat,e),-1,axis=1)
    g=np.stack([np.einsum('btsi,btsj,bts->bsij',r,inp,(inp[...,0]>=0)==k) for k in (0,1)],axis=2)
    g=g/np.maximum(64,2*np.linalg.norm(g,axis=(-1,-2),keepdims=True))
    m=g@q.swapaxes(-2,-1)
    s=.1*(m-m.swapaxes(-2,-1))
    new=op.copy()
    new[...,:162]=np.linalg.solve(np.eye(9)-s,(np.eye(9)+s)@q).reshape(len(q),16,-1)
    new[...,162]=a+.2*np.clip((v[...,0]*err).mean(1),-.5,.5)
    new[...,163]=b+.2*np.clip(err.mean(1),-.5,.5)
    return new,inp,v,p,r
def next_block(i):
    k,o=divmod(i,2)
    x=world(k,o)
    z=load(i);b=CUT[region('Returns',0)]
    log=compute(k,x,0,True)[-1]
    new,inp,v,p,r=grad(log[b,:,:164],log[b,:,164:],x[b[:,None]*64+np.arange(65)])
    same=lambda x,y:np.testing.assert_allclose(x,y,atol=1.e-9,rtol=0)
    same(v[:,-1],log[b+1,:,164:])
    choice=z['pick'][0,b,:,0].astype(int)
    live=log[b+1,:,:164]
    restored=np.where((choice>=0)[:,:,None],log[choice,np.arange(16),:164],new)
    same(restored,live)
    own=new.copy();own[:,0]=live[:,0]
    others=live.copy();others[:,0]=new[:,0]
    stats=z['stats'][0,b]
    dates=stats[:,7].astype(int)
    joint=np.where((stats[:,2]>np.log(128))[:,None,None],log[dates,:,:164],new)
    y=x[(b[:,None]+1)*64+np.arange(65)]
    arms=[]
    for on in [new,own,others,live,joint]:
        p=fwd(on,v[:,-1],y)[2]
        arms.append(((p-y[:,1:])**2).mean(1))
    out=np.stack(arms,1)
    same(out[:,3],z['loss'][0,b+1]/B)
    same((out[:,0]-out[:,3]).sum(1)*32,z['stats'][0,b+1,1])
    return dict(loss=out.tolist(),dates=choice.tolist(),best=dates.tolist())
def data():
    rec=[next_block(i) for i in range(24)]
    m=np.array([r['loss'] for r in rec])[:,:,:,0].reshape(12,2,6,5).mean(1)
    z=dict(records=rec)
    direct=np.array([VIS[j-1] in 'ABC' for j in region('Returns',0)])
    for lab,mask in [('all',np.ones(6,bool)),('controlled',direct),('raw',~direct)]:
        a=m[:,mask].mean(1)
        res=dict(mse=a.mean(0).tolist(),change=[stat(a[:,0]-q) for q in a.T],
                 vs=[stat(q-a[:,3]) for q in a.T])
        z[lab]=res
        print(lab,mask,res['mse'],[(round(v['mean'],4),round(v['lo'],4),round(v['hi'],4)) for v in res['vs']])
    d=np.array([len(set(a)-{-1}) for v in rec for a in v['dates']])
    print('distinct',np.bincount(d),'switched listener',sum(a[0]>=0 for v in rec for a in v['dates']))
    return z
if __name__=='__main__':
    (BASE/'attribution.json').write_text(json.dumps(data(),indent=2,allow_nan=False)+'\n')
