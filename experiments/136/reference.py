"""Independent batch upper computation, clocks and gain checks on the same observed examples."""
from precheck import *
def check():
    i=0;n=16;L=512;d=n*16
    a=System(i);u=Upper(i,16);middle=Upper(i)
    ids=np.arange(1024,dtype=np.int32)
    examples=np.empty((1024,9,n,12));Q=np.zeros((L,d));Us=np.empty((L,9,d))
    moments=np.zeros((9,n,2));prevZ=np.zeros(4*n);B=[];
    physical=np.zeros((9,n//4,2))
    M=np.zeros_like(Q);mean=np.zeros(d)
    for l,(x,c,g,truth) in zip(range(L),link(i,0)):
        debug=np.empty(9*32*4*n+9*d)
        h=a.step(x,c,g,truth,ids,examples,debug)
        pred=debug[:9*32*4*n].reshape(9,32,n,4)
        U=Us[l]=debug[9*32*4*n:].reshape(9,d)
        P,Z=a.mid.transpose(1,0,2);B.append(a.mid.copy())
        if len(B)==16:
            orig,obs=np.concatenate(B).transpose(1,0,2)
            obs=obs.copy()
            eq(ch.Upper.step(middle,obs,obs)[0],orig)
            B=[]
        X=np.vstack((prevZ,Z[:-1])).reshape(32,n,4);prevZ=Z[-1].copy()
        Q[l]=np.einsum('tij,tik->ijk',(Z-P).reshape(32,n,4),X).ravel()/32
        eq(U[1],0.)
        eq(U[8],mean)
        C=np.einsum('tij,tik->ijk',X,X)/32
        tau=np.trace(C,axis1=1,axis2=2)[:,None,None]
        M[l]=(4*Q[l].reshape(n,4,4)/np.where(tau>0,tau,1)).ravel()
        mean=.75*mean+.25*M[l]
        eq(M[l],a.state[:d])
        given=np.zeros((n,4,4));given.reshape(-1,4,4,4)[:,2:,1,0]=2*truth[:,None]
        eq(U[7],given.ravel())
        v=.5*np.einsum('mijk,tik->mtij',U.reshape(9,n,4,4),X)
        def gain(s):return np.clip(s[...,0]/np.where(s[...,1]>0,s[...,1],1.),0,4)
        z=P.reshape(1,32,n,4)+v*gain(moments)[:,None,:,None]
        z[np.arange(9)!=1]=np.clip(z[np.arange(9)!=1],-1,1)
        eq(z,pred)
        for idx in np.unique(g):
            eq(h[:,idx,6],1024*np.count_nonzero(gain(moments)[:,g==idx]>=4,axis=1))
            eq(h[:,idx,5],8*np.square(P.reshape(32,n,4)+2*v-Z.reshape(32,n,4))[:,:,g==idx].sum((1,2,3)))
        moments=.75*moments+np.stack([(v*(Z-P).reshape(32,n,4)).sum((1,3)),(v*v).sum((1,3))],-1)
        eq(a.cv[:,:n],moments)
        eq(h[:,:,3].sum(1),np.square(U-M[l]).sum(1)*64)
        eq(h[:,:,2].sum(1),np.square(z-Z.reshape(32,n,4)).sum((1,2,3))*8)
        eq(h[:,:,5].sum(1),np.square(P.reshape(32,n,4)+2*v-Z.reshape(32,n,4)).sum((1,2,3))*8)
        # Recompute all gain updates vectorially, checking the physical path periodically.
        if l<3 or l%64==0 or l==511:
            u0,p,y,b=a.buf[:,:4].transpose(1,0,2)
            V=.5*np.einsum('mtijk,tbik->mtbij',z.reshape(9,32,n//4,4,4),u0.reshape(32,32,n//4,4))
            E=((y-p)*b).reshape(32,32,n//4,4)
            changes=np.stack([(E*V).sum((2,4)),(b.reshape(32,32,n//4,4)*V*V).sum((2,4))],-1)
            gains=[]
            for j in range(32):
                gains.append(gain(physical))
                physical=.75*physical+changes[:,j]
            out=np.clip(p+(V*np.stack(gains,1)[:,:,None,:,None]).reshape(9,1024,n),-1,1)
            eq(out,examples[:,:,:,4].transpose(1,0,2));eq(h[:,:,0].sum(1),np.square(out-y).sum((1,2)))
            eq(physical,a.cv[:,n:])
        else:physical=a.cv[:,n:].copy()
    a.close()
    f,cut=ch.Upper.step(u,M,M)
    eq(Us[:,5],f)
    reconstruct(M,Us,a)
    print('Reproduced top and middle chronology, proposals, gains, scores and sampled physical descents.')

def reconstruct(M,Us,a):
    n=a.n;L=len(M);s=n//4
    Y=M.reshape(L,s,64)
    X=np.concatenate((np.zeros_like(Y[:1]),Y[:-1]))
    old=np.concatenate((np.zeros_like(Y[:1]),X[:-1]))
    I=np.repeat(np.arange(s),3);J=I^np.tile([1,2,3],s)
    def norm(x,alt=0):
        den=np.linalg.norm(x,axis=-1,keepdims=True)
        return np.where(den>0,x/np.where(den>0,den,1.),alt)
    def fit(x,d):
        return x/np.where(d>0,d,1.)
    def group(x):
        return x.reshape(-1,s,3,64).sum(2).reshape(-1,64*s)
    initial=norm(rng(0,941).normal(size=(len(I),2,64)))
    for m in [0,3,4,2]:
        u,v=initial.transpose(1,0,2)
        W=np.zeros_like(u) if m!=2 else np.zeros((len(I),64,64))
        for t in range(0,L,128):
            sl=slice(t,t+128)
            x=X[sl][:,J];y=Y[sl][:,I]
            def send(x):return (x*u).sum(-1,keepdims=True)
            if m==2:
                eq(Us[sl,2],group(np.einsum('dij,tdj->tdi',W,x)))
                W=fit(np.einsum('tdi,tdj->dij',y,x),np.square(x).sum((0,2))[:,None,None]/64)
                continue
            S=send(x)
            eq(Us[sl,m],group(W*S))
            if m==0:eq(Us[sl,6],group(W*send(old[sl][:,J])))
            response=(y*v).sum(-1,keepdims=True) if m==0 else S
            D=(y*S).sum(0)
            if m!=4:u=norm(u+norm((x*response).sum(0)),u)
            v=norm(D,v);W=fit(D,(S*S).sum(0))
        if m!=2:
            eq(np.hstack([u,v,W]),a.links[{0:0,3:1,4:2}[m],:,:192])
            assert np.max(np.linalg.matrix_rank(W[:,:,None]*u[:,None,:]))<=1
        else:eq(W.reshape(len(I),-1),a.full[:,:4096])
    print('Direct batch and all contacts independently matched.')

def zero():
    a=System(0)
    z=np.zeros(16*16)
    fn=bind('contacts','ii'+'p'*6)
    old=a.links.copy()
    fn(16,127,*ptr(a.links,a.full,z,z,z,None))
    eq(a.links,old);eq(a.full,0.)
    a.close()
if __name__=='__main__':
    zero();check()
