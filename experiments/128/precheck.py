from run import *
import copy
def close(a,b):np.testing.assert_allclose(a,b,rtol=3e-9,atol=3e-10)
def dense(T,W,n):
    ns=n//2-1
    # Expand each site's physical response without using the local recurrence for G or D.
    L=np.empty((ns,n,4));H=L.copy()
    L[:n//4]=np.eye(n).reshape(n,-1,4).transpose(1,0,2)
    for i in range(ns-1):
        k=2*(i%2)
        L[n//4+i//2,:,k:k+2]=L[i]@T[i,1].T
    for i in range(ns-1,-1,-1):
        H[i]=L[i]@W[i]
        if i<ns-1:
            k=2*(i%2)
            H[i]+=H[n//4+i//2,:,k:k+2]@T[i,0]
    return H,L
def check(i):
    x,kind,wire,signs,coin=world(i);n=len(x[0]);t=cut(i)
    for j in (1,3,5):
        z=x[t[j]:t[j+1]];idx=np.flatnonzero(wire[j])
        close(np.abs(z[:,idx]),np.tile([.6,1.],(len(z),n//8)))
        src=np.sign(z[:-1,idx]).repeat(2,1)*signs.ravel()*(1-2*(j==3))
        close(z[1:,np.arange(n)%8>=4],src)
    close(wire[1],wire[5]);close((wire[1]+wire[3]).reshape(-1,8)[:,:4],1)
    for m in range(11):
        a=Agent(i,m);other=copy.deepcopy(a);different=copy.deepcopy(a)
        first=old.Cascade(i);ordinary=prev.Agent(i,1) if m==1 else None
        last_d=np.zeros(n);last_seen=np.zeros(n);values=np.zeros(n)
        for l in [0,512]:
            data=x[l:l+512];coins=coin[l:l+512];w=wire[1]
            T=first.T.copy()
            r=a.step(data,coins,w,True)
            u,p,bid,mask,raw,slope,q,inside,d,pending=r.transpose(1,0,2)
            close(mask[:,::2]+mask[:,1::2],1.)
            left=.5+.25*np.sign(bid[:,::2]-bid[:,1::2])
            prob=np.stack([left,1-left],2).reshape(512,n)
            close(mask[:,::2],coins<left);close(p,np.clip(raw,-1.,1.))
            corrupt=data.copy();corrupt[mask==0]=np.nan
            np.testing.assert_array_equal(other.step(corrupt,coins,w),r)
            if l==0:
                v=data.copy();v[236:]=-.79
                new=different.step(v,coins,w)
                close(new[:236],r[:236]);close(new[236,:5],r[236,:5])
            comp=np.where(mask,data,p)
            close(u[1:],comp[:-1])
            preds=first.step(np.ascontiguousarray(np.vstack((u,comp[-1]))),[])[0]
            close(preds[0],raw)
            if m in (8,9):continue
            close(a.state[:n],comp[-1])
            for key in ['W','cv','T','last','cov','prev']:
                close(getattr(first,key),getattr(a.tree,key));close(getattr(other.tree,key),getattr(a.tree,key))
            if m==1:
                z=ordinary.step(data,coins)
                close(z[:,[0,2,3,4,6]],r[:,:5])
            close(d,np.vstack((last_d,(comp-p)[:-1])));last_d=comp[-1]-p[-1]
            close(pending,np.vstack((last_seen,mask[:-1])));last_seen=mask[-1]
            if m==0:
                for b in range(16):
                    W,D,G=a.blocks[b].transpose(1,0,2,3)
                    H,L=dense(T,W,n)
                    close(D,L.transpose(0,2,1)@H);close(G,H.transpose(0,2,1)@H)
                    J=np.hstack(H[:n//4]);out=J.copy()
                    for h in range(0,n,4):out[h:h+4,h:h+4]=0
                    sl=slice(b*32,b*32+32)
                    e=(data-raw)[sl];rhat=e*mask[sl]/prob[sl]
                    close(slope[sl],2*d[sl]*(rhat@out))
                    close(q[sl],d[sl]**2*(out**2).sum(0))
                    close(inside[sl]+slope[sl]+q[sl],2*d[sl]*(rhat@J)+d[sl]**2*(J**2).sum(0))
                    avg=np.zeros_like(e)
                    for draw in [.125,.375,.625,.875]:
                        seen=np.stack([draw<left[sl],draw>=left[sl]],2).reshape(32,n)
                        avg+=seen*e/prob[sl]/4
                    close(avg,e)
                    tick=b*32
                    k=np.argmax(np.abs(d[tick]));keep=np.arange(n)//4!=k//4
                    pred=raw[tick];intercept=pred-J@u[tick];omit=u[tick].copy();omit[k]-=d[tick,k]
                    diff=data[tick]-intercept-J@omit
                    close(((diff**2-e[0]**2)[keep]).sum(),q[tick,k]+2*d[tick,k]*e[0]@out[:,k])
            credit=[slope+q,None,q,slope,slope+q+inside,inside,slope+q,(comp-p)**2]
            for tick in range(512):
                np.testing.assert_allclose(bid[tick],w if m==10 else values[np.arange(n)^1] if m==6 else values,atol=1e-12)
                if m not in (1,10):
                    use=(mask if m==7 else pending)[tick].astype(bool)
                    values[use]+=(credit[m][tick,use]-values[use])/32
            close(values,a.state[n:2*n])
    print(n,'delayed feedback, hidden replacement, prior learner, dense response, draws and worlds verified',flush=True)
if __name__=='__main__':
    for i in range(3):check(i)
