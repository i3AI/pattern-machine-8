"""Independent batch upper computation, clocks and gain checks on the same observed examples."""
from precheck import *
def check():
    i=0;n=16;L=512;d=n*16
    a=System(i);u=Upper(i,16);middle=Upper(i)
    ids=np.arange(1024,dtype=np.int32)
    examples=np.empty((1024,9,n,12));Q=np.zeros((L,d));Us=np.empty((L,9,d))
    moments=np.zeros((9,n,2));prevZ=np.zeros(4*n);B=[];smooth=np.zeros(d)
    physical=np.zeros((9,n//4,2))
    M=np.zeros_like(Q);mean=np.zeros(d);lessons={m:np.empty_like(Q) for m in [0,3,5,6]}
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
        eq(Q[l],a.state[:d])
        eq(U[1],0.)
        eq(U[4],smooth);smooth=.75*smooth+.25*Q[l]
        eq(U[8],mean)
        C=np.einsum('tij,tik->ijk',X,X)/32
        tau=np.trace(C,axis1=1,axis2=2)[:,None,None]
        M[l]=(4*Q[l].reshape(n,4,4)/np.where(tau>0,tau,1)).ravel()
        mean=.75*mean+.25*M[l]
        for m in lessons:
            F=U[m].reshape(n,4,4);D={0:C,3:np.eye(4)*tau/4,5:0*C,6:np.roll(C,-1,(1,2))}[m]
            lessons[m][l]=M[l] if m==5 else (F+(Q[l].reshape(n,4,4)-F@D)/np.where(tau>0,tau,1)).ravel()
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
        eq(h[:,:,3].sum(1),np.square(U-Q[l]).sum(1)*64)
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
    f,cut=ch.Upper.step(u,Q,Q)
    eq(Us[:,2],f)
    for m in lessons:
        eq(ch.Upper.step(Upper(i,16),M,lessons[m])[0],Us[:,m])
    print('Reproduced top and middle chronology, proposals, gains, scores and sampled physical descents.')
if __name__=='__main__':check()
