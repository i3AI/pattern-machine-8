from run import *
def close(a,b,tol=2e-10):np.testing.assert_allclose(a,b,atol=tol,rtol=tol)
def groups_all(n):
    return [*groups(n),slice(n//2-2,n//2-1)]
def ratio(c,v):
    return np.clip(c/np.where(v>0,v,1),0,1)
def signals(x,T,k):
    n=x.shape[1];z=np.zeros((len(x),2*n-4));z[:,:n]=x
    for s in groups(n):
        l,h=s.start,s.stop
        z[:,n+2*l:n+2*h]=np.einsum('tij,ikj->tik',z[:,4*l:4*h].reshape(len(x),-1,4),T[s,k]).reshape(len(x),-1)
    return z
def matrix(T,n):
    E=signals(np.eye(n),T,1)
    D=np.einsum('tik,ijk->tij',E[:,:-4].reshape(n,-1,4),T[:,2]).reshape(n,n-4)
    return np.column_stack([D,E[:,-4:]])
def proposal(x,T,W,last):
    n=len(W);z=signals(x,T,0);prior=np.vstack([last,z[:-1]])
    j=np.minimum(np.arange(n)//2,n//2-2)
    F=np.concatenate([z.reshape(len(x),-1,4),prior.reshape(len(x),-1,4),np.ones((len(x),n//2-1,1))],2)
    return np.sum(F[:,j]*W,axis=2)
def allg(n,c,v,perm):
    g=ratio(c,v);level=g.copy()
    for s in groups_all(n):level[s]=ratio(c[s].sum(),v[s].sum())
    return np.stack([g,level,np.full_like(g,ratio(c.sum(),v.sum())),g[perm],g*0+1,np.arange(len(g))==len(g)-1])
def check(i):
    n=cfg(i)[1];r=n//2-2;g=rng(i,99);x=g.normal(size=(513,n))
    T=align.start(i);order=np.arange(n,dtype=np.int32)
    W=g.normal(size=(n,9))*.1;last=g.normal(size=2*n-4);p=np.empty((512,n))
    log,*_=align.epoch(x,order,T,W,last.copy(),np.zeros((r,4)),p,np.empty_like(p))
    perm=np.stack([g.permutation(r+1) for _ in range(16)]).astype(np.int32)
    def one(z):return express(z,T,log,last,perm,np.zeros(r+1),np.zeros(r+1))
    y,pr,gs,charge,tail=one(x);close(y[4],p)
    xx=x.copy();xx[316:]*=-1;close(one(xx)[0][:,:316],y[:,:316])
    A=matrix(T,n);ids=np.minimum(r,np.arange(n)//2);c=np.zeros(r+1);v=c.copy()
    for b in range(16):
        s=slice(32*b,32*b+32)
        Z=signals(x[:512],T,0)
        f=proposal(x[s],T,log[b],Z[s.start-1] if b else last);label=x[1:][s]@A
        close(gs[b],allg(n,c,v,perm[b]))
        ff=gs[b,:,ids].T[:,None,:]*f
        close(ff@A.T,y[:,s])
        close(charge[:,b].sum(1),((x[1:][s]-y[:,s])**2).sum((1,2)))
        # Leave one site's two (or four) outputs out of the actual synthesized prediction.
        j=b%(r+1);removed=ff[0].copy();removed[:,ids==j]=0
        diff=((removed@A.T-x[1:][s])**2).sum()-((y[0,s]-x[1:][s])**2).sum()
        u=gs[b,0,j];close(diff,2*u*pr[b,j,0]-u*u*pr[b,j,1])
        for k in range(r+1):
            a=f[:,ids==k];d=label[:,ids==k];R=np.linalg.qr(g.normal(size=(a.shape[1],a.shape[1])))[0]
            close(pr[b,k],[((a@R)*(d@R)).sum(),((a@R)**2).sum()])
            if b==15:close(tail[k],[a[-1]@d[-1],a[-1]@a[-1]])
        c=.75*c+pr[b,:,0]/128;v=.75*v+pr[b,:,1]/128
    t=cut(i);X=world(i)
    for j in (10,11):
        s=X[t[j]:t[j+1]];z=rng(i,j).normal(size=s.shape)
        mask=np.repeat(active(i,j),4)
        close(s[:,~mask],z[:,~mask]);close(s[1:,mask],.8*s[:-1,mask]+.6*z[1:,mask])
    assert (active(i,10)^active(i,11)).all()
    for j in CONTROL:
        P,Q=frames(i,j);H=np.vstack([P,Q]);close(H@H.T,np.eye(len(H)))
        Z=rng(i,j).normal(size=(32770,n))[:,align.perm(i,j)]
        for a in range(len(P)):
            offset=0 if j==7 and a==1-(i//3%2) else 1
            target=(.8 if a%2 else -.8)*(Z[offset:offset+32768]@P[a^1])+.6*(Z[2:]@Q[a])
            close(X[t[j]:t[j+1]]@Q[a],target)
    print(i,n,'charges, deletion, gain, invariance, control and generators passed',flush=True)
if __name__=='__main__':
    for i in (0,4,2):check(i)
