from run import *
import importlib.util
def close(a,b,tol=1e-10):np.testing.assert_allclose(a,b,atol=tol,rtol=tol)
def previous():
    spec=importlib.util.spec_from_file_location('old',BASE.parent/'116'/'run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def forward(X,v,m,erase=False,omit=False):
    n=len(v);out=[];W=v[:,:2].copy()
    if omit:W[-2,1]=W[-1,0]=0
    h=np.zeros(n) if erase else v[:,6].copy()
    clean=X
    for sl in layers(n):
        z=clean.reshape(-1,2)
        out.extend((W[sl]*z).sum(1)+v[sl,2])
        a=v[sl,3];p=v[sl,5]
        u=z[:,0]*np.cos(a)+z[:,1]*np.sin(a)
        if m==6 and sl.start==0:
            clean=(u+h[sl])/np.sqrt(2);h[sl]=u
        else:
            clean=np.cos(p)*u+np.sin(p)*h[sl];h[sl]=np.sin(p)*u-np.cos(p)*h[sl]
    out.extend(W[-2:]@clean+v[-2:,2])
    return out@basis(v[:-2,4]),h

def trials(n):
    g=np.random.default_rng(171+n);N=1536
    x=g.normal(size=(N+1,n));w=np.zeros((n,7));w[:,:5]=g.normal(size=(n,5))
    timing=np.zeros((N//B,n))
    for m in range(8):
        init=initial(0,w,m)
        p,q,e,v,c,err,energy,t=tree(x,init,timing,m,True)
        for step in [0,512,1024]:
            for expect,erase,omit in [(p,False,False),(q,False,True),(e,True,False)]:
                P,h=forward(x[step],v[step//B],m,erase,omit)
                close(expect[step],P)
                if not erase:close(h[:-2],t[step,:-2,5])
        if m==3:
            old=previous()
            args=np.zeros((N//B,n,2));sign=np.ones((N//512,n))
            P,Q,V,*_=old.tree(x,w[:,:5].copy(),args,1,sign)
            close(p,P);close(q,Q);close(v[:,:,:5],V);close(e,p)
        if m!=0:continue
        # Represent fixed input sequences as a two-coordinate time series
        # for each site. Offset all its angles holding child outputs fixed.
        z=np.hstack((x[:-1],t[:,:-2,2]))[:,:2*(n-2)].reshape(N,n-2,2)
        def shift(da,dt):
            a=np.repeat(v[:-1,:-2,3]+da,B,axis=0)
            phi=np.repeat(v[:-1,:-2,5]+dt,B,axis=0)
            U=z[:,:,0]*np.cos(a)+z[:,:,1]*np.sin(a)
            F=np.empty_like(U);h=0.
            for k,(u,co,si) in enumerate(zip(U,np.cos(phi),np.sin(phi))):
                F[k]=co*u+si*h;h=si*u-co*h
            return F
        eps=1.e-6
        close(shift(0,0),t[:,:-2,2])
        close((shift(eps,0)-shift(-eps,0))/(2*eps),t[:,:-2,4],1.e-7)
        close((shift(0,eps)-shift(0,-eps))/(2*eps),t[:,:-2,3],1.e-7)
        var=0
        for start in range(0,N,512):
            pair=t[start:start+512,:-2]
            f=pair[:,:,1]
            u=(pair[:,:,2:4]*f[:,:,None]).reshape(2,256,n-2,2).mean(1)
            G=(u[0]*u[1,:,::-1]).mean(1)
            var=.75*var+.25*G**2
            close(v[start//B+16,:-2,5],v[start//B,:-2,5]+.12*G/np.sqrt(var+1.e-8))
        alt=x.copy();alt[513:]+=20;np.testing.assert_array_equal(tree(alt,init,timing,m)[0][:513],p[:513])
        # Before the first map update, changing a subtree's entire history
        # must not change the training measurements returned to it.
        for sl in layers(n):
            alt=x[:513].copy();alt[:,:n//(sl.stop-sl.start)]+=5
            new=tree(alt,init,timing[:16],m,True)[-1]
            close(new[:,sl.start,:2],t[:512,sl.start,:2])
    print('passed',n,flush=True)

def worldcheck(i,x):
    P,Q=frames(i);M=np.vstack((P,Q));close(M@M.T,np.eye(4))
    n=x.shape[1];t=cut(i)
    for j in (0,2,4,7):
        R=rng(i,j).normal(size=(32770,n));V=x[t[j]:t[j+1]]
        close(V@P.T,R[2:]@P.T)
        for a in (0,1):
            d=int(delayed(i,j)==a);b=1-a
            pred=(2*b-1)*.8*(V[:len(V)-1-d]@P[a])
            close(V[1+d:]@Q[b]-pred,.6*(R[3+d:]@Q[b]))
if __name__=='__main__':
    for n in [8,32,128]:trials(n)
    for i in range(36):worldcheck(i,world(i)[0])
    print('36 generators and both delay directions checked')
