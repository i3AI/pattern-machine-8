"""Preflight for the mixed law and ordered decomposition, independent of fitting."""
from world import *
def close(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
def check_law():
    for i in range(36):
        n=cfg(i)[1]
        for j in (13,14):
            H,L=dynamics(i,j);P,Q=frames(i,j)
            close(H@H.T+L@L.T,np.eye(n))
            close(np.linalg.norm(H,2),(.6+np.sqrt(1.36))/2)
            close(n-np.trace(L@L.T),.25*n+.72)
            error=L@L.T+(H-.5*np.eye(n))@(H-.5*np.eye(n)).T
            close(n-np.trace(error),.25*n)
            close(Q@error@Q.T,.75*np.eye(2))
            close(Q@L@L.T@Q.T,.39*np.eye(2))
            close((H-.5*np.eye(n))@P.T,(.6 if j==13 else -.6)*np.column_stack((Q[1],-Q[0])))
def check_ledger():
    g=np.random.default_rng(683)
    for n in (8,32,128):
        x=g.normal(size=(128,n));y=x.copy()
        # R maps each physical residual to the next layer in row convention.
        R=np.eye(n);terms=[];maps=[];corrections=[]
        while True:
            k=y.shape[1];proposal=g.normal(size=y.shape)
            c=proposal*np.repeat(g.random((len(y),k//4)),4,axis=1)
            terms.append((2*c*y-c*c).sum(-1));corrections.append(c);maps.append(R)
            if k==4:break
            T=np.linalg.qr(g.normal(size=(k//4,4,4)))[0][:,:2]
            U=np.zeros((k,k//2))
            for j,v in enumerate(T):U[4*j:4*j+4,2*j:2*j+2]=v.T
            y=(y-c).reshape(len(x),-1,4)
            y=np.einsum('bsk,smk->bsm',y,T).reshape(len(x),-1)
            R=R@U;close(R.T@R,np.eye(k//2))
        total=sum(c@R.T for c,R in zip(corrections,maps))
        kept=np.zeros_like(x)
        for j in range(len(terms)):
            close((((x-kept)**2)-((x-total)**2)).sum(1),sum(terms[j:]))
            kept+=corrections[j]@maps[j].T
        close(y,(x-total+corrections[-1]@maps[-1].T)@maps[-1])
if __name__=='__main__':
    check_law();check_ledger()
    print('All 72 mixed laws, 3 widths and all prefix truncations verified')
