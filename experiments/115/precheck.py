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
    r=np.random.default_rng(115+n);K=6
    x=r.normal(size=(K*B+1,n));w=r.normal(size=(n,5));w[:,4]=w[:,3]
    true=r.normal(size=(K,n,2));true[:,-2:]=w[-2:,3:]
    for m in range(8):
        p,q,log,cost,err,tr=tree(x,w,true,m,True)
        C=0
        for k in range(K):
            v=log[k];u=log[k+1]
            sl=slice(B*k,B*k+B);X=x[:-1][sl];Y=x[1:][sl]
            f,A=independent(X,v);close(A@A.T,np.eye(n))
            close(f@A,p[sl]);close(independent(X,v,True)[0]@A,q[sl])
            e=Y@A.T-f;close((e*e).sum(0),cost[k])
            I=pairs(X,v[:,3]);O=pairs(Y,v[:,4])
            g=np.einsum('ti,tij->ij',e,np.concatenate((I,np.ones((B,n,1))),2))/B
            close(u[:,:3],v[:,:3]+.12*np.clip(g,-1,1))
            if m<4:
                C=.88*C+.12*np.einsum('tni,tnj->nij',O[:,:-2],I[:,:-2])/B
                close(C,tr[k,:-2].reshape(-1,2,2))
                L,_,R=np.linalg.svd(C)
                l=L[:,:,1];r0=R[:,1]
                if m==3:l=r0=np.linalg.eigh(C@C.transpose(0,2,1)+C.transpose(0,2,1)@C)[1][:,:,0]
                for j,ref in [(3,l if m==2 else r0),(4,r0 if m==1 else l)]:
                    a=u[:-2,j];close(np.abs((np.column_stack((np.cos(a),np.sin(a)))*ref).sum(1)),1)
                    assert (np.abs(a-v[:-2,j])<=np.pi/2+1.e-12).all()
            elif m==4:
                d=np.stack((np.cos(v[:,4]),np.sin(v[:,4])),1)
                update=np.mean(e*(d*O).sum(2),0)
                close(u[:-2,3],v[:-2,3]+.12*np.clip(update[:-2],-1,1));close(u[:,3],u[:,4])
        alt=x.copy();alt[65:]+=100
        np.testing.assert_array_equal(p[:65],tree(alt,w,true,m)[0][:65])
    # The most private and most external directions are complementary.
    T=.8*np.linalg.qr(r.normal(size=(n,n)))[0];C=T[:2,:2]
    close(T[2:,:2].T@T[2:,:2],.64*np.eye(2)-C.T@C)
    close(T[:2,2:]@T[:2,2:].T,.64*np.eye(2)-C@C.T)
    print(n,'conservation, local updates, synthesis, causality OK')
if __name__=='__main__':
    for n in (8,32,128):check(n)
