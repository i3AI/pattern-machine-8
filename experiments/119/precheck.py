from run import *
import importlib.util
def close(a,b,tol=1e-10):np.testing.assert_allclose(a,b,atol=tol,rtol=tol)
def previous():
    spec=importlib.util.spec_from_file_location('old',BASE.parent/'118'/'run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def channels(x,w,links,k):
    n=len(w);z=np.zeros((len(x),2*n));z[:,:n]=x
    for sl in layers(n):
        indices=links[2*sl.start:2*sl.stop].reshape(-1,2)
        z[:,n+sl.start:n+sl.stop]=z[:,indices[:,0]]*np.cos(w[sl,k])+z[:,indices[:,1]]*np.sin(w[sl,k])
    return z
def forward(x,prev,w,links):
    n=len(w);z=channels(x,w,links,3)
    last=np.vstack([prev,z[:-1]])
    idx=links[:-2].reshape(-1,2);idx=np.vstack([idx,idx[-1]])
    f=(z[:,idx]*w[:,:2]).sum(-1)+w[:,2]+(last[:,idx]*w[:,5:7]).sum(-1)
    q=f.copy()
    for k in range(2):
        i=n-2+k;l=idx[i,1-k]
        q[:,i]-=w[i,1-k]*z[:,l]+w[i,6-k]*last[:,l]
    # basis expansion by unit impulses, details first
    y=channels(np.eye(n),w,links,4)
    d=y[:,idx[:-2,1]]*np.cos(w[:-2,4])-y[:,idx[:-2,0]]*np.sin(w[:-2,4])
    A=np.column_stack([d,y[:,2*n-4:2*n-2]])
    close(A@A.T,np.eye(n))
    return f@A.T,q@A.T
def scores(v):
    return [sum(np.linalg.svd(v[[a,b],k:k+4],compute_uv=False)[-1]**2
         for a,b in pairs for k in (0,4)) for pairs in [[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]]]
def move(n,links,act):
    links=links.astype(int);after=links.copy()
    for i in range(n//2,n-1):
        if act[i]:
            l,r=2*(links[2*i:2*i+2]-n)
            a,b=l+1,r+int(act[i])-1
            after[a],after[b]=links[b],links[a]
    return after
def trials(i):
    k,n=cfg(i);g=np.random.default_rng(n)
    x=g.normal(size=(2049,n));w=np.zeros((n,8));w[:,:7]=g.normal(size=(n,7))*.2
    probe=np.arange(0,2048,B);a=tree(i,x,w,0,probe)
    b=tree(i,x,w,1,probe);old=np.zeros((n,13));old[:,:7]=w[:,:7]
    u,v=previous().tree(x,old,1)[:2]
    close(b[0],u);close(b[1],v);close(b[0][:512],a[0][:512])
    xx=x.copy();xx[722:]*=-1
    c=tree(i,xx,w,0,probe)
    close(c[0][:722],a[0][:722]);close(c[1][:722],a[1][:722])
    for m in (0,3,4):
        p,q,log,cost,err,links,sample,tests=tree(i,x,w,m,probe)
        act=actions(tests)
        last=np.zeros(2*n);previous_y=np.zeros(2*n)
        for j in range(4):
            sl=slice(j*512,(j+1)*512);L=links[j];W=log[j];top=2*n-4
            X=channels(x[:-1][sl],W,L,3);Y=channels(x[1:][sl],W,L,4)
            pp,qq=forward(x[:-1][sl][:32],last,W,L);close(pp,p[sl][:32]);close(qq,q[sl][:32])
            if m==4:
                P,Q=frames(i,0)
                U=np.column_stack([channels(P,W,L,3).T,np.zeros((2*n,2)),channels(Q,W,L,4).T,np.zeros((2*n,2))])
            for h in (0,1):
                if m!=4:
                    S=slice(h*256,h*256+256);A=np.vstack([last,X[:-1]]);D=np.vstack([previous_y,Y[:-1]])
                    F=(Y if m==0 else X)[S,top:top+2];G=(X if m==0 else Y)[S,top:top+2]
                    U=np.column_stack([X[S].T@F,A[S].T@F,Y[S].T@G,Y[S].T@(A if m==0 else D)[S,top:top+2]])
                for r in range(n//2,n-1):
                    nodes=L[2*r:2*r+2]-n
                    v=U[L.reshape(-1,2)[nodes].flatten()]
                    close(tests[j,r,h],scores(v),tol=2e-9)
            close(move(n,L,act[j]),links[j+1]);last=X[-1];previous_y=Y[-1]
    print(n,'all quartet scores, edits, chronological cuts, identity, 118 equivalence passed')
if __name__=='__main__':
    for i in range(3):trials(i)
