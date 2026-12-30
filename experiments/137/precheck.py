from run import *
def eq(u,v):np.testing.assert_allclose(u,v,atol=1e-9,rtol=1e-9)
def frame(s):
    b=s[...,:64].reshape(*s.shape[:-1],4,16)
    g=b@b.swapaxes(-2,-1)
    eq(g,np.broadcast_to(np.eye(4),g.shape))
    eq((s[...,64:68]**2).sum(-1),1.)
def verify(i):
    n=cfg(i)[1];L=1024
    ids=np.arange(L,dtype=np.int32)
    q=np.zeros((L,10,n,12));p=q.copy()
    for m in models:
        a,b,cx=[System(i,m) for _ in range(3)]
        for l,(x,c,g,h) in zip(range(6),link(i,0)):
            z=a.run(x,c,g,ids,q)
            v=q[:,m]
            eq(v[:,:,2],x)
            eq(v[:,::2,3]+v[:,1::2,3],1.)
            eq(v[:,:,4],np.clip(v[:,:,1]+v[:,:,5]*v[:,:,6],-1,1))
            eq((v[:,:,7:11].reshape(L,-1,4,4)@v[:,:,0].reshape(L,-1,4,1)).reshape(L,n),v[:,:,6])
            eq(v[1:,:,0],np.where(v[:-1,:,3],v[:-1,:,2],v[:-1,:,4]))
            eq(z[:,2].sum(),L*n);eq(z[:,3].sum(),L*n/2)
            eq(z[:,0].sum(),np.square(v[:,:,2]-v[:,:,4]).sum())
            eq(z[:,1].sum(),(np.square(v[:,:,2]-v[:,:,4])*(1-v[:,:,3])).sum())
            y=x.copy();y[v[:,:,3]==0]*=-1.
            b.run(y,c,g,ids,p)
            eq(np.delete(p[:,m],2,2),np.delete(v,2,2));eq(a.state(),b.state())
            frame(a.state())
            if l==5:
                y=x.copy();y[115:]*=-1.
            else:y=x
            cx.run(y,c,g,ids,p)
            eq(p[:115,m],v[:115]);eq(np.delete(p[115,m],2,1),np.delete(v[115],2,1))
        if m==3:eq(a.state()[:,:,:64],init(i)[:,:,4:])
        for a0 in [a,b,cx]:a0.close()
    print('Masked outcomes, timing, physical products, exposures and frames checked',n,flush=True)
if __name__=='__main__':
    print('Bytes per allocated unit',unit_size())
    for i in range(3):verify(i)
