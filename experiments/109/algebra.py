"""Independent algebra tests. No training worlds and no changes to live state."""
import numpy as np

def apply(A,x):return np.einsum('nij,nj->ni',A,x)
def trans(A,x):return np.einsum('nji,nj->ni',A,x)
def outer(x,y):return x[:,:,None]*y[:,None,:]
def route(v,step=1):
    return np.column_stack((v[:,0],np.roll(v[:,1:],step,axis=0)))

def direction(A,X,G):
    h=np.zeros(A.shape[:2]);s=0.;tape=[]
    for x,g in zip(X,G):
        z=h.copy()
        z[:,0]=abs(h[:,0])
        u=apply(A,x)
        d=-trans(A,z+u/2)
        s+=np.sum(g*d)
        tape.append((x,g,h,z,u))
        h=route(z+u)
    r=np.zeros_like(h);grad=np.zeros_like(A)
    for x,g,h,z,u in tape[::-1]:
        w=apply(A,g)
        grad+=outer(r,x)-outer(z,g)-(outer(u,g)+outer(w,x))/2
        dh=r-w
        dh[:,0]*=np.where(h[:,0]<0,-1.,1.)
        r=route(dh,-1)
    return s,grad

def forward(A,raw,targets,lower,eps):
    # A separate smooth recurrent consumer feeds back into the active inputs.
    n=len(A);K=np.zeros((n,9,9))
    K[:,4:,:4]=eps*A/2;K-=K.transpose(0,2,1).copy()
    Q=np.linalg.solve(np.eye(9)-K,np.eye(9)+K)
    np.testing.assert_allclose(Q@Q.transpose(0,2,1),np.broadcast_to(np.eye(9),Q.shape),atol=2e-14)
    h=np.zeros((n,5));prev=np.zeros((n,4));loss=0.
    X=[];G=[]
    for tick,y in zip(raw,targets):
        x=tick+apply(lower,np.roll(prev,-1,axis=0))
        h[:,0]=abs(h[:,0])
        o=apply(Q,np.column_stack((x,h)))
        prev=o[:,:4]
        h=route(o[:,4:])
        X.append(x);G.append(y-prev)
        loss+=.5*np.sum((y-prev)**2)
    # Active derivatives along this route are identity at zero.
    if eps==0:
        np.testing.assert_array_equal(prev,X[-1])
        for t in range(len(G)-1,0,-1):
            G[t-1]+=np.roll(trans(lower,G[t]),1,axis=0)
    return loss,np.array(X),np.array(G)

def main():
    close=np.testing.assert_allclose
    A=np.zeros((8,5,4));X=np.zeros((2,8,4));G=X.copy()
    X[0,1,0]=1;G[1,2,2]=1
    A[1,1,0]=1
    s,d=direction(A,X,G)
    assert s==0 and d[2,1,2]==-1
    A[2,1,2]=-1
    assert direction(A,X,G)[0]==1
    A[1,1,0]=0
    assert direction(A,X,G)[0]==0
    rng=np.random.default_rng(109)
    for n in [8,40]:
        for k in range(4):
            raw,targets=rng.normal(size=(2,32,n,4))
            lower=rng.normal(size=(n,4,4))*.1
            A=rng.normal(size=(n,5,4))
            A/=np.linalg.norm(A,axis=(1,2),keepdims=True)
            def f(e):return forward(A,raw,targets,lower,e)
            loss,X,G=f(0.)
            s,grad=direction(A,X,G)
            close(np.sum(grad*A),2*s,atol=1e-10)
            for _ in range(3):
                v=rng.normal(size=A.shape);v/=np.linalg.norm(v)
                def val(e):return direction(A+e*v,X,G)[0]
                close((val(1e-6)-val(-1e-6))/2e-6,(v*grad).sum(),atol=1e-6)
            # Positive one-sided changes. Cancel the leading finite-step error.
            def estimate(e):return (loss-f(e)[0])/(e*e)
            a,b=estimate(.002),estimate(.001)
            close((4*b-a)/3,s,atol=3e-5,rtol=1e-6)
            assert abs(b-s)<abs(a-s)*.45+1e-5
        print('Verified joint effect, recurrence, local returns and directional gradient for',n,'upper sites')
if __name__=='__main__':main()
