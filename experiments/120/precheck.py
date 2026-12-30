from run import *
from frames import check
def close(a,b,tol=2e-10):np.testing.assert_allclose(a,b,rtol=tol,atol=tol)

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
def predict(x,T,w,last):
    n=len(w);z=signals(x,T,0);prior=np.vstack([last,z[:-1]])
    j=np.minimum(np.arange(n)//2,n//2-2)
    features=np.concatenate([z.reshape(len(x),-1,4),prior.reshape(len(x),-1,4),np.ones((len(x),n//2-1,1))],2)
    f=(features[:,j]*w).sum(-1);A=matrix(T,n)
    q=f.copy();q[:,-4:]=0
    spun=features[0,-1].copy();spun[:2]=[-spun[1],spun[0]]
    u=f[0].copy();u[-4:]=w[-4:]@spun
    return f@A.T,q@A.T,u@A.T,features

def trial(i):
    n=cfg(i)[1];r=n//2-2;g=rng(i,97);T=start(i)
    close(matrix(T,n)@matrix(T,n).T,np.eye(n))
    x=g.normal(size=(513,n));order=g.permutation(n).astype(np.int32)
    W=g.normal(size=(n,9))*.1;last=g.normal(size=2*n-4);prev=g.normal(size=(r,4))
    def execute(raw):
        p=np.empty((512,n));q=np.empty_like(p)
        return (p,q,epoch(raw,order,T,W.copy(),last.copy(),prev.copy(),p,q,True))
    p,q,(log,M,c,rot,comp,trace,err)=execute(x)
    xx=x.copy();xx[323:]*=-2
    other=execute(xx)[0];close(other[:323],p[:323])
    X=signals(x[:-1,order],T,0);Y=signals(x[1:,order],T,1)
    for s in groups(n):
        width=n//(s.stop-s.start)
        for j in range(s.start,s.stop):
            sl=slice((j-s.start)*width,(j-s.start+1)*width)
            for a,v,k in [(0,X,0),(1,Y,1)]:
                source=x[a:512+a,order].copy()
                source[:,sl]=0
                close(trace[:,j,4*a:4*a+4],signals(source,T,k)[:,-4:])
    for b in range(16):
        l=b*32;sl=slice(l,l+32)
        pred,cutcopy,spin,F=predict(x[sl,order],T,log[b],X[l-1] if b else last)
        close(p[sl,order],pred);close(q[sl,order],cutcopy)
        if not b:close(rot[order],spin);close(comp,p[0])
        e=(x[l+1:l+33,order]-pred)@matrix(T,n)
        close(c[b],(e**2).sum(0))
        if b<15:
            j=np.minimum(np.arange(n)//2,r)
            close(log[b+1],log[b]+.12*np.clip((e[:,:,None]*F[:,j]).mean(0),-1,1))
    for j in range(r):
        a=X[:,4*j:4*j+4];h=Y[:,4*j:4*j+4];d=trace[:,j,:4];f=trace[:,j,4:]
        u=np.vstack([last[4*j:4*j+4],a[:-1]]);v=np.vstack([prev[j],d[:-1]])
        for k in range(2):
            s=slice(k*256,(k+1)*256)
            close(M[k,j,0],np.hstack([a[s].T@f[s],u[s].T@f[s]])/256)
            close(M[k,j,1],np.hstack([h[s].T@d[s],h[s].T@v[s]])/256)
    for m in range(6):
        z=update(T,np.zeros((r,2,4,4)),M,m,g)
        close(matrix(z,n)@matrix(z,n).T,np.eye(n))
        if m==4:close(T,z)
    x,w=world(i);bds=cut(i)
    assert (np.flatnonzero(mask(i)==0)==bds[1:]-1).all()
    for j in CONTROL:
        P,Q=frames(i,j)
        # Recover each physical target from the independent innovations, including Over.
        z=rng(i,j).normal(size=(32770,n))[:,perm(i,j)]
        visit=x[bds[j]:bds[j+1]]
        close(visit@P.T,z[2:]@P.T)
        for a in range(len(Q)):
            src=a+1 if a%2==0 else a-1
            offset=0 if (j==7 and src==i//3%2) else 1
            pred=(.8 if a%2 else -.8)*(z[offset:offset+32768]@P[src])
            close(visit@Q[a],pred+.6*(z[2:]@Q[a]))
        H=np.vstack([P,Q]);close(H@H.T,np.eye(len(H)))
        assert np.linalg.matrix_rank(P.T@Q)==(4 if j==9 else 2)
    # Reconstruct old input from its own generator under new seed.
    save=old.rng;old.rng=rng
    try:
        y,v=old.world(i);close(x[:len(y)-1],y[:-1]);close(w,v)
        probe=np.array([0,32,512])
        close(old.tree(i,x[:1025],w,1,probe)[0],old.tree(i,y[:1025],v,1,probe)[0])
        for flag in (False,True):close(old.flat(x[:1025],flag),old.flat(y[:1025],flag))
    finally:old.rng=save
    print(n,'rank, masks, exteriors, moments, updates, causality, interventions, controls verified',flush=True)
if __name__=='__main__':
    check()
    for i in range(6):trial(i)
