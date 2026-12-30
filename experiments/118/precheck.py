from run import *
import importlib.util
def close(a,b,tol=1e-10):np.testing.assert_allclose(a,b,atol=tol,rtol=tol)
def previous():
    spec=importlib.util.spec_from_file_location('old',BASE.parent/'116'/'run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def pairs(x,angles):
    out=[]
    for sl in layers(x.shape[1]):
        z=x.reshape(len(x),-1,2);out.append(z)
        x=z[:,:,0]*np.cos(angles[sl])+z[:,:,1]*np.sin(angles[sl])
    return np.concatenate([*out,np.repeat(x[:,None,:],2,axis=1)],axis=1)
def trials(n):
    g=np.random.default_rng(n);N=1536
    x=g.normal(size=(N+1,n));w=np.zeros((n,13));w[:,:5]=g.normal(size=(n,5));w[:-1,7]=.35
    for m in range(8):
        v=initial([8,32,128].index(n),w,m)
        if m==5:v[:,7]=0
        p,q,e,log,c,err,tr=tree(x,v,m,True)
        if m==5:
            P,Q,V,*_=previous().tree(x,v[:,:5].copy(),np.zeros((N//32,n,2)),1,np.ones((N//512,n)))
            close(p,P);close(q,Q);close(log[:,:,:5],V);close(p,e)
        for t in [0,512,1024]:
            a=log[t//32]
            I=pairs(x[t:t+32],a[:,3]);A=basis(a[:-2,4])
            h=tr[t:t+32,:,:][:,list(range(n-1))+[n-2],2:4]
            now=np.einsum('tni,ni->tn',I,a[:,:2])+a[:,2]
            forecast=now+np.einsum('tni,ni->tn',h,a[:,5:7])
            cutpred=forecast.copy()
            for j in (0,1):
                cutpred[:,j-2]-=a[j-2,1-j]*I[:,j-2,1-j]+a[j-2,6-j]*h[:,j-2,1-j]
            close(forecast@A,p[t:t+32]);close(now@A,e[t:t+32]);close(cutpred@A,q[t:t+32])
            dy=x[t+1:t+33]@A.T-forecast
            close((dy**2).sum(0),c[t//32])
            if m!=5:
                grad=(dy[:,:,None]*h).mean(0)
                close(log[t//32+1,:,5:7],a[:,5:7]+.12*np.clip(grad,-1,1))
        if m:continue
        alt=x.copy();alt[760:]+=3
        close(tree(alt,v,m)[0][:760],p[:760],0)
        for sl in layers(n):
            alt=x[:513].copy();alt[:,:n//(sl.stop-sl.start)]+=3
            new=tree(alt,v,m,True)[-1]
            close(new[:,sl.start,[0,1,4]],tr[:512,sl.start,[0,1,4]])
        def offset(h):
            hist=np.zeros((n-1,2));result=[]
            for b,row in enumerate(log[:-1:16]):
                r=row[:-1,7,None]+h
                for u in pairs(x[b*512:b*512+512],row[:,3]):
                    result.append(hist)
                    hist=r*hist+np.sqrt(1-r*r)*u[:-1]
            return np.array(result)
        close(offset(0),tr[:,:-1,2:4])
        eps=1.e-6;close((offset(eps)-offset(-eps))/(2*eps),tr[:,:-1,5:7],1e-7)
        var=0;mom=[0,0]
        for k in range(3):
            t=512*k;sl=slice(t,t+512);u=log[16*k];nextmap=log[16*k+16]
            A=basis(u[:-2,4]);dy=(x[1:][sl]-p[sl])@A.T
            dh=tr[sl,:-1,5:7];dh=np.concatenate((dh,dh[:,-1:]),axis=1)
            dv=log[16*k:16*(k+1),:,5:7].repeat(B,axis=0)
            G=(dy*(dh*dv).sum(2)).mean(0);G[-2]+=G[-1]
            var=.75*var+.25*G**2
            close(nextmap[:-1,7],np.clip(u[:,7]+.12*G/np.sqrt(var+1e-8),-.95,.95)[:-1])
            for side in (0,1):
                raw=pairs(x[t+side:t+side+512],u[:,3+side])[:,:-2]
                T=tr[sl,:-2]
                hist=raw*T[:,:,4,None] if side else T[:,:,2:4]*T[:,:,1,None]
                two=np.stack([raw*T[:,:,1-side,None],hist],axis=-1)
                F,S=two.reshape(2,256,n-2,2,2).mean(1)
                M=F@S.transpose(0,2,1)
                mom[side]=.75*mom[side]+.125*(M+M.transpose(0,2,1))
                l=np.linalg.eigh(mom[side])[1][:,:,1]
                a=nextmap[:-2,3+side]
                close(abs(l[:,0]*np.cos(a)+l[:,1]*np.sin(a)),1)
    print(n,'updates, causal exclusion, intervention, derivative and identity passed',flush=True)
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
    for j in (8,9):
        R=rng(i,j).normal(size=(32777,n));V=x[t[j]:t[j+1]]
        close(V@P.T,R[9:]@P.T)
        for a in (0,1):
            b=1-a
            if a==delayed(i,j):
                coef=sign(i,j)**np.arange(8)/np.sqrt(8);close(coef@coef,1)
                v=np.convolve(R@P[a],coef,mode='valid')[:len(V)]
            else:v=R[8:-1]@P[a]
            close(V@Q[b],(2*b-1)*.8*v+.6*(R[9:]@Q[b]))
if __name__=='__main__':
    for n in [8,32,128]:trials(n)
    for i in range(36):worldcheck(i,world(i)[0])
    print('36 generators and windows checked')
