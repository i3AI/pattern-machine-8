from run import *
import copy
def close(a,b):np.testing.assert_allclose(a,b,atol=2e-10,rtol=3e-10)
def check(i):
    x,kind,wire,signs,coin=world(i);n=len(x[0]);t=cut(i)
    for j in (1,3,5):
        z=x[t[j]:t[j+1]];idx=np.flatnonzero(wire[j])
        close(np.abs(z[:,idx]),np.tile([.6,1.],(len(z),n//8)))
        s=np.sign(z[:-1,idx]).reshape(len(z)-1,-1,2)
        if j==3:s[:,far(i),1]=s[:,far(i)[::-1],1]
        close(z[1:,np.arange(n)%8>=4],s.repeat(2,2).reshape(len(s),-1)*signs.ravel()*(1-2*(j==3)))
    a=Agent(i,0)
    for l in (0,t[1],t[3],t[5]):
        b=copy.deepcopy(a);b.route=3;T=b.tree.T.copy()
        j=np.searchsorted(t[1:],l,side='right')
        args=(x[l:l+512],coin[l:l+512],wire[j])
        out=a.step(*args);close(out,b.step(*args))
        r=n//2-2
        V=reverse(a.M)
        for h in (0,1):
            for k in (0,4):close(V[:,:,h,:,k:k+4],a.M[:,:,1-h,:,k:k+4].swapaxes(2,3))
        z=sum(a.M[0,:,::-1,:,k:k+4].swapaxes(-1,-2)@a.M[1,:,::-1,:,k:k+4] for k in (0,4))
        close(a.C,.75*b.C+.125*(z+z.swapaxes(-1,-2)))
        close(a.R@a.R.swapaxes(-1,-2),np.tile(np.eye(2),(r,2,1,1)))
        close(np.trace(a.R@a.C@a.R.swapaxes(-1,-2),axis1=-2,axis2=-1),np.linalg.eigvalsh(a.C)[:,:,-2:].sum(2))
        # Expand the exterior of every site to raw channels for the last input.
        U=np.zeros((r,2,n));E=np.zeros((r+1,4,n))
        for h in range(r):
            nodes=4*h+np.arange(4)
            w=np.eye(n)[nodes] if 4*h<n else U.reshape(-1,n)[nodes-n]
            U[h]=T[h,0]@w
        for h in reversed(range(r)):
            parent=n//4+h//2
            E[h,:2]=U[h^1]
            if parent<r:E[h,2:]=b.R[parent,0]@E[parent]
            close(E[h]@U[h].T,0.)
        close(a.tree.prev.reshape(-1,4)[:r],E[:r]@out[-1,0])
    for m in range(8):
        a=Agent(i,m);b=copy.deepcopy(a)
        other=base.Agent(i,a.m)
        for j in (1,3):
            l=t[j];data=x[l:l+512];args=coin[l:l+512],wire[j]
            y=a.step(data,*args)
            alt=data.copy();alt[y[:,3]==0]=.314
            close(y,b.step(alt,*args))
            if m%4==1:close(y,other.step(data,*args))
            if m>=4:
                threshold=.5+.25*(wire[j,::2]-wire[j,1::2])
                close(y[:,3,::2],args[0]<threshold)
    print(n,'world, filters, matched access, hidden inputs and reference checked')
if __name__=='__main__':
    for i in range(3):check(i)
