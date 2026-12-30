from run import *
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
def verify(i):
    n=cfg(i)[1];s=n//4;assert all(cut(i)%1024==0)
    A,B,C=[System(i) for _ in range(3)]
    ids=np.arange(1024,dtype=np.int32)
    q=np.zeros((1024,9,n,12));p=np.zeros_like(q)
    for j in (0,1):
        late,d,polar,H=layout(i,j)
        eq(H[1:,late][:,0],H[:-1,~late][:,0])
        gen=rng(i,920+j);coeff=gen.choice([-1.,1.],(32769,s));old=gen.choice([-1.,1.],(s,2))
        for k,(x,c,g,truth) in zip(range(5),link(i,j)):
            eq(truth,d*H[k]);eq(g[::4]%4,2*late)
            prevx=np.vstack((old[None],x.reshape(1024,s,4)[:-1,:,:2]))
            old=x[-1].reshape(s,4)[:,:2].copy()
            a=coeff[np.arange(1024)//32+k*32]
            b=coeff[np.arange(1024)//32+k*32+1]
            v=(x.reshape(1024,s,4)[:,:,2:]*polar).mean(2)
            assert abs((v*prevx[:,:,0]*b).mean()-.45)<.05
            assert abs((v*prevx[:,:,1]*a*truth).mean()-.45)<.05
            h=A.step(x,c,g,truth,ids,q)
            eq(q[:,1,:,4],A.buf[:,4]);eq(q[:,0,:,3],A.buf[:,3])
            eq(q[:,0,::2,3]+q[:,0,1::2,3],1.)
            y=x.copy();y[A.buf[:,3]==0]*=-1
            B.step(y,c,g,-truth,ids,p)
            eq(np.delete(q[:,[0,1,2,3,4,5,6,8]],2,3),np.delete(p[:,[0,1,2,3,4,5,6,8]],2,3))
            eq(A.state,B.state);eq(A.cv[[0,1,2,3,4,5,6,8]],B.cv[[0,1,2,3,4,5,6,8]])
            y=x.copy()
            if j==1 and k==4:y[115:]*=-1
            C.step(y,c,g,truth,ids,p)
            eq(q[:115],p[:115]);eq(np.delete(q[115],2,2),np.delete(p[115],2,2))
            eq(h[:,:,4].sum(1),n*1024)
            eq(h[:,:,0].sum(1),np.square(q[:,:,:,4]-q[:,:,:,2]).sum((0,2)))
    for sys0 in (A,B,C):sys0.close()
    print(n,'truth, budgets, physical forecasts, chronology and perturbations pass',flush=True)
def teacher():
    fn=dll.lesson135;fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4;fn.restype=None
    g=rng(0,151)
    X=g.normal(size=(40,32,4))
    X[0]=0;X[1,:,2:]=0
    F=g.normal(size=(40,4,4));r=g.normal(size=X.shape)
    C=X.transpose(0,2,1)@X/32;Q=r.transpose(0,2,1)@X/32
    tau=np.trace(C,axis1=1,axis2=2)[:,None,None]
    for m in (0,3,5,6):
        T=np.empty_like(Q);fn(len(F),m,*ptr(F,Q,C,T))
        D={0:C,3:np.eye(4)*tau/4,5:C*0,6:np.roll(C,-1,(1,2))}[m]
        if m==5:eq(T,4*Q/np.maximum(tau,1e-10))
        else:eq(T,F+(Q-F@D)/np.maximum(tau,1e-10))
        if m==0:
            eq(T[1,:,2:],F[1,:,2:])
            def err(W):return np.square(r-X@W.transpose(0,2,1)).sum((1,2))
            assert np.all(err(T)<=err(F)+1e-10)
    print('Verified local lessons including zero trace and null directions.')
if __name__=='__main__':
    teacher()
    for i in range(3):verify(i)
