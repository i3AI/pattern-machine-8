from run import *
from algebra import close,check_law,check_ledger

def operators(T,n):
    # Dense row maps from physical coordinates to each incoming group.
    I=np.eye(n);ops=[]
    for k in (0,1):
        a=I;stack=[I]
        for sl in groups(n):
            a=np.einsum('bsi,sji->bsj',a.reshape(n,-1,4),T[sl,k]).reshape(n,-1)
            stack.append(a)
        ops.append(stack)
    return ops

def raw_local(X,last,W):
    n=X.shape[1];F=np.concatenate([X.reshape(-1,n//4,4),np.vstack((last,X[:-1])).reshape(-1,n//4,4),np.ones((len(X),n//4,1))],axis=2)
    return np.einsum('tsi,sji->tsj',F,W.reshape(n//4,4,9)).reshape(-1,n),F

def check(i):
    n=cfg(i)[1];gen=rng(i,132);c=Cascade(i)
    W=gen.normal(size=c.W.shape)*.15;last=gen.normal(size=2*n-4)
    c.W[:]=W;c.last[:]=last;c.cv[:]=gen.uniform(.1,1,size=c.cv.shape)
    x=gen.normal(size=(513,n));ticks=np.arange(512)
    T=c.T.copy();cv=c.cv.copy();prev=c.prev.copy()
    import copy
    alt=copy.deepcopy(c)
    p,pr,tail,g,log,signals,err,trace,M=c.step(x,ticks,True)
    xx=x.copy();xx[248:]*=-2
    close(p[:,:248],alt.step(xx,ticks)[0][:,:248])
    A,Bs=operators(T,n)
    f,y,base,E=trace.transpose(1,0,2)
    close(E,np.concatenate([x[:-1]@a for a in A],1))
    close(signals[:,0,:-4],E);close(signals[:,1,:-4],np.vstack((last,E[:-1])))
    close(signals[:,2,:-4],f);close(signals[:,3,:-4],y)
    allx=signals[:,0].copy();allx[:,-4:]=E[:,-4:]
    allprev=signals[:,1].copy();allprev[:,-4:]=signals[:,1,-8:-4]
    feat=np.concatenate([allx.reshape(512,-1,4),allprev.reshape(512,-1,4),np.ones((512,n//2,1))],2)
    for b in range(16):
        h=slice(b*32,b*32+32)
        close(log[b*32],W);close(g[b],np.clip(cv[:,0]/cv[:,1],0,1))
        fp=(feat[h,:,None,:]*W.reshape(n//2,4,9)).sum(3)
        close(fp.reshape(32,-1),signals[h,2])
        lab=signals[h,3].reshape(32,n//2,4)
        grad=np.einsum('tij,tik->ijk',lab-fp,feat[h])/32
        W+=.12*np.clip(grad.reshape(2*n,9),-1,1)
        pv=np.stack([(lab*fp).sum((0,2)),(fp**2).sum((0,2))],axis=1)
        close(pv,pr[b]);cv=.75*cv+pv/128
    close(W,c.W);close(cv,c.cv)
    at=np.repeat(g,32,0)
    F=f*np.repeat(at[:,:-1],4,1)
    # At every prefix, compare local credits with a physical truncation.
    z=x[1:].copy();gain=np.zeros(512);plain=np.zeros_like(z)
    zero=(z*z).sum(1)
    for j,(s,H) in enumerate(zip(layers(n),Bs)):
        sl=slice(4*s.start,4*s.stop)
        close(z@H,y[:,sl])
        gain+=((2*y[:,sl]-F[:,sl])*F[:,sl]).sum(1)
        z-=F[:,sl]@H.T;plain+=f[:,sl]@H.T
        close(gain,zero-(z*z).sum(1))
        if j==0:close(p[1],x[1:]-z)
        if j==len(Bs)-2:close(p[3],x[1:]-z)
    close(p[0],x[1:]-z);close(p[4],plain)
    close((x[1:]-p[1])@Bs[-1],signals[:,3,-4:])
    close(p[2],p[1]+(at[:,-1,None]*signals[:,2,-4:])@Bs[-1].T)
    # Reconstruct exterior sums from the same level's disjoint inputs.
    for j,s in enumerate(groups(n)):
        sl=slice(4*s.start,4*s.stop)
        for u in range(s.start,s.stop):
            X=E[:,sl].copy();Y=(y-F)[:,sl].copy();a=slice(4*(u-s.start),4*(u-s.start+1))
            X[:,a]=0;Y[:,a]=0
            # Exterior Y is the top label with the sibling aggregates including
            # corrections at each ancestor, excluding the path's own ancestors.
            EX=X@(A[j].T@A[-1]);EY=np.zeros_like(EX)
            child=u
            for v in range(j,len(Bs)-1):
                peer=child^1
                sub=slice(4*peer,4*peer+4)
                d=2*(peer-layers(n)[v].start)
                EY+=((y[:,sub]-F[:,sub])@T[peer,1].T)@(Bs[v+1][:,d:d+2].T@Bs[-1])
                child=(n+2*child)//4
            l=slice(4*u,4*u+4)
            for a in range(2):
                h=slice(256*a,256*a+256)
                close(M[a,u,0],np.column_stack((E[h,l].T@EY[h],signals[h,1,l].T@EY[h])))
                close(M[a,u,1],(y[h,l]-F[h,l]).T@np.column_stack((EX[h],np.vstack((prev[u],EX[:-1]))[h])))
    print('preflight',n,'causality, hierarchy, bridge and every truncation passed',flush=True)
def prefix():
    i=0;x=express.world(i);a=express.simulate(i);s=Split(i)
    for l in range(0,1024,512):
        y=s.step(x[l:l+513]);ix=(a['time']>=l)&(a['time']<l+512)
        np.testing.assert_array_equal(y[a['time'][ix]-l],a['examples'][0,ix])
        loss=((y-x[l+1:l+513])**2).sum(1).reshape(-1,32).sum(1)
        np.testing.assert_array_equal(loss,a['loss'][0,l//32:l//32+16])
    print('Split matches 121 on two complete initial intervals')
if __name__=='__main__':
    check_law();check_ledger()
    for i in range(3):check(i)
    prefix()
