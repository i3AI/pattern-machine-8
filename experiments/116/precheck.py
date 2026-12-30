from run import *
def close(a,b,tol=2.e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=tol)
def pairs(x,angles):
    out=[]
    for sl in layers(x.shape[1]):
        z=x.reshape(len(x),-1,2);out.append(z)
        x=z[:,:,0]*np.cos(angles[sl])+z[:,:,1]*np.sin(angles[sl])
    return np.concatenate([*out,np.repeat(x[:,None,:],2,axis=1)],axis=1)
def independent(x,w,omit=False):
    V=pairs(x,w[:,3])
    f=np.einsum('tni,ni->tn',V,w[:,:2])+w[:,2]
    if omit:f[:,-2:]-=V[:,-1,::-1]*w[[-2,-1],[1,0]]
    return f,basis(w[:-2,4])
def check(n):
    r=np.random.default_rng(116+n);K=3
    x=r.normal(size=(K*512+1,n));w=r.normal(size=(n,5));w[:,4]=w[:,3]
    true=np.repeat(r.normal(size=(K,n,2)),16,axis=0)
    signs=r.choice([-1.,1.],size=(K,n))
    exterior=np.ones((n-2,n))
    for depth,sl in enumerate(layers(n)):
        for j,i in enumerate(range(sl.start,sl.stop)):
            exterior[i,j*(2<<depth):(j+1)*(2<<depth)]=0.
    initial=None
    for m in range(8):
        p,q,log,cost,err,tr=tree(x,w,true,m,signs,True)
        if m==0:initial=p[:512]
        if m<7:np.testing.assert_array_equal(initial,p[:512])
        alt=x.copy();alt[545:]+=1
        np.testing.assert_array_equal(p[:545],tree(alt,w,true,m,signs)[0][:545])
        C=[0,0];lag=0
        for k in range(K):
            v=log[k*16];u=log[(k+1)*16];sl=slice(k*512,(k+1)*512)
            X=x[:-1][sl];Y=x[1:][sl]
            f,A=independent(X[:B],v);close(A@A.T,np.eye(n))
            close(f@A,p[sl][:B]);close(independent(X[:B],v,True)[0]@A,q[sl][:B])
            e=Y[:B]@A.T-f;close((e*e).sum(0),cost[k*16])
            I=pairs(X,v[:,3])[:,:-2];O=pairs(Y,v[:,4])[:,:-2]
            if m in (5,7):continue
            if m==4:
                lag=.75*lag+.25*np.einsum('tni,tnj->nij',O,I)/512
                L,_,R=np.linalg.svd(lag)
            for j,z in enumerate([X,Y]):
                if m==4:ref=R[:,1] if j==0 else L[:,:,1]
                else:
                    if m==0 or m==3:direction=signs[k if not m else 0]
                    else:
                        a=true[16*k,:-2,j] if m==6 else v[:-2,3+j]
                        direction=basis(a)[-2:].sum(0)
                    last=z@(exterior*direction).T
                    if m==2:
                        if k==0:buf=[None,None] if j==0 else buf
                        a=last[-64:].copy()
                        last=np.vstack((buf[j] if k else np.zeros_like(a),last[:-64]))
                        buf[j]=a
                    close(last,tr[sl,:-2,j])
                    g=last[:,:,None]*(I if j else O)
                    left=g[:256].mean(0);right=g[256:].mean(0)
                    M=left[:,:,None]*right[:,None,:]
                    C[j]=.75*C[j]+.125*(M+M.transpose(0,2,1))
                    ref=np.linalg.eigh(C[j])[1][:,:,1]
                side=(1-j if m!=4 else j)
                a=u[:-2,3+side];close(np.abs((np.column_stack((np.cos(a),np.sin(a)))*ref).sum(1)),1)
                assert np.max(np.abs(a-v[:-2,3+side]))<=np.pi/2+1.e-10
    print(n,'causality, exclusion, synthesis, clock and directions OK')
if __name__=='__main__':
    import itertools
    A=np.random.default_rng(116).normal(size=(2,8))
    g=np.array(list(itertools.product([-1.,1.],repeat=8)))@A.T
    close(g.T@g/len(g),A@A.T)
    for n in (8,32,128):check(n)
