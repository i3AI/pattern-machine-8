from run import *
FORK=['Retrieve','Own','Shift','Scalar','Joint','Entry','Undo 11','Undo 14','Undo both','Undo 10','Undo 15','Controls','Pair','Fit']
HOLD=slice(512,-1)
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

def decisions(op,bank,h,x):
    # Five independent fork states. All alternatives are scored before the next block.
    ar=np.arange(16)
    q,a,b=parts(op)
    u,v,p=fwd(op,h,x[None])
    err=x[None,1:]-p
    # Recreate successor correction and curvature at each tick on each live trajectory.
    ret=np.zeros((5,16,8));H=np.zeros((5,16,8,8));lm=np.zeros((5,16))
    gs=[];hs=[];ls=[]
    for t in range(63,-1,-1):
        gs.append(ret);hs.append(H);ls.append(lm)
        w=q[:,ar,(x[t]>=0).astype(int)]
        c=w[:,:,0,1:];r=w[:,:,1:,1:]
        v1=a[...,None]*c
        ret=np.roll(v1*err[:,t,:,None]+np.einsum('nsij,nsi->nsj',r,ret),-1,1)
        own=v1[...,None]*v1[...,None,:]
        H=np.roll(own+r.swapaxes(-1,-2)@H@r,-1,1)
        lm=np.roll(((v1*v1).sum(2)+lm*(r*r).sum((2,3)))/8,-1,1)
    gs=np.stack(gs[::-1],1);hs=np.stack(hs[::-1],1);ls=np.stack(ls[::-1],1)
    gs[2]=np.roll(gs[2],8,1);hs[2]=np.roll(hs[2],8,1)
    # Own, Scalar and Shift only change the valuation, with no updates of any parameters.
    gs[1]=0;hs[1]=0
    hs[3]=ls[3,...,None,None]*np.eye(8)
    scores=[]
    for mat,alpha,bias in zip(*parts(bank[:-1])):
        out=np.einsum('tsij,ntsj->ntsi',mat[ar,(x[:-1]>=0).astype(int)],u)
        dp=out[:,:,:,1:]-v[:,:,:,1:]
        de=x[None,1:]-(alpha*out[:,:,:,0]+bias)
        value=(err**2-de**2)/2+(dp*gs).sum(-1)-np.einsum('ntsi,ntsij,ntsj->nts',dp,hs,dp)/2
        scores.append(value.sum(1))
    scores=np.stack(scores)
    counter=fwd(bank[:-1],np.tile(h[4:5],(len(bank)-1,1,1)),x[None])[2]
    scores[:,4,:]=(.5*((err[4]**2).sum()-((x[None,1:]-counter)**2).sum((1,2))))[:,None]
    return v[:,-1],p[:,:,0],scores

def play(op,initial,x):
    h=initial.copy()
    out=[]
    for t in range(0,len(x)-1,64):
        _,v,p=fwd(op,h,x[None,t:t+65])
        h=v[:,-1];out.append(p[:,:,0])
    return np.concatenate(out,1)

def fork(i):
    k,o=divmod(i,2);r=load(i);bank=r['bank'];h=r['h']
    x=world(k,o)[0][A:E+1]
    n=len(bank);ar=np.arange(16)
    active=np.full((5,16),n-1)
    state=np.tile(h,(5,1,1))
    choices=[];scores=[];pred=[]
    for b in range(8):
        state,p,s=decisions(bank[active,ar],bank,state,x[b*64:b*64+65])
        active=np.where(s.max(0)>np.log(128),s.argmax(0),active)
        choices.append(active);scores.append(s);pred.append(p)
    active2=np.tile(active[0],(6,1))
    for j,sites in enumerate([[11],[14],[11,14],[10],[15],[10,15]]):
        active2[j,sites]=n-1
    held=play(bank[np.concatenate([active,active2]),ar],np.concatenate([state,np.tile(state[:1],(6,1,1))]),x[512:])
    sp=np.array([(a,b) for a in range(n) for b in range(n)])
    idx=np.full((len(sp),16),n-1);idx[:,[11,14]]=sp
    pop=np.concatenate([bank,bank[idx,ar]])
    runs=play(pop,np.tile(h,(len(pop),1,1)),x)
    windows=runs[:n]
    loss=((runs[n:,:512]-x[1:513,0])**2).mean(1)
    best=loss.argmin()
    p=np.full((len(FORK),2048),np.nan)
    p[:5,:512]=np.concatenate(pred,1)
    p[:5,512:]=held[:5];p[5]=windows[-1]
    p[6:12,512:]=held[5:];p[12,512:]=runs[n+best,512:]
    rank=[]
    for a in range(512,2047,64):
        sl=slice(a,min(2047,a+64))
        y=x[1:,0][sl]
        X=np.column_stack([np.ones(len(y)),windows[:,sl].T])
        coef,_,rk,_=np.linalg.lstsq(X,y,rcond=None)
        p[13,sl]=X@coef
        rank.append(rk)
    p[:,-1]=np.nan
    np.testing.assert_allclose(p[:5,:64],np.tile(r['far'][0,:64],(5,1)),rtol=0,atol=1e-10)
    assert np.all(np.isfinite(p[:,HOLD]))
    return dict(p=p,whole=windows,rank=rank,choice=choices,score=scores,pair=sp[best],search=loss)
def fpath(i):return BASE/'forks'/f'{i:02d}.npz'
def read(i):
    with np.load(fpath(i)) as g:return dict(g)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        d=fork(i)
        np.savez_compressed(fpath(i),**d)
        print(i,flush=True)
