"""Independent batch upper computation, clocks and gain checks on the same observed examples."""
from precheck import *
def check():
    i=0;n=16;L=512;d=n*16
    a=System(i);u=Upper(i,16);middle=Upper(i)
    ids=np.arange(1024,dtype=np.int32)
    examples=np.empty((1024,8,n,12));Q=np.zeros((L,d));Us=np.empty((L,8,d))
    moments=np.zeros((8,n,2));prevZ=np.zeros(4*n);B=[];smooth=np.zeros(d)
    physical=np.zeros((8,n//4,2))
    for l,(x,c,g,truth) in zip(range(L),link(i,0)):
        debug=np.empty(8*32*4*n+8*d)
        h=a.step(x,c,g,truth,ids,examples,debug)
        pred=debug[:8*32*4*n].reshape(8,32,n,4)
        U=Us[l]=debug[8*32*4*n:].reshape(8,d)
        P,Z=a.mid.transpose(1,0,2);B.append(a.mid.copy())
        if len(B)==16:
            orig,obs=np.concatenate(B).transpose(1,0,2)
            obs=obs.copy()
            eq(ch.Upper.step(middle,obs,obs)[0],orig)
            B=[]
        X=np.vstack((prevZ,Z[:-1])).reshape(32,n,4);prevZ=Z[-1].copy()
        Q[l]=np.einsum('tij,tik->ijk',(Z-P).reshape(32,n,4),X).ravel()/32
        eq(Q[l],a.state[:d])
        eq(U[1:3],0);eq(U[3],Q[l-1] if l else 0.)
        eq(U[4],smooth);smooth=.75*smooth+.25*Q[l]
        eq(U[6],Us[l-16,0] if l>=16 else 0)
        given=np.zeros((n,4,4));given.reshape(-1,4,4,4)[:,2:,1,0]=2*truth[:,None]
        eq(U[7],given.ravel())
        v=.5*np.einsum('mijk,tik->mtij',U.reshape(8,n,4,4),X)
        def gain(s):return np.clip(s[...,0]/np.where(s[...,1]>0,s[...,1],1.),0,4)
        z=P.reshape(1,32,n,4)+v*gain(moments)[:,None,:,None]
        z[np.arange(8)!=1]=np.clip(z[np.arange(8)!=1],-1,1)
        eq(z,pred)
        moments=.75*moments+np.stack([(v*(Z-P).reshape(32,n,4)).sum((1,3)),(v*v).sum((1,3))],-1)
        eq(a.cv[:,:n],moments)
        eq(h[:,:,3].sum(1),np.square(U-Q[l]).sum(1)*64)
        eq(h[:,:,2].sum(1),np.square(z-Z.reshape(32,n,4)).sum((1,2,3))*8)
        # Recompute all gain updates vectorially, checking the physical path periodically.
        if l<3 or l%64==0 or l==511:
            u0,p,y,b=a.buf[:,:4].transpose(1,0,2)
            V=.5*np.einsum('mtijk,tbik->mtbij',z.reshape(8,32,n//4,4,4),u0.reshape(32,32,n//4,4))
            E=((y-p)*b).reshape(32,32,n//4,4)
            changes=np.stack([(E*V).sum((2,4)),(b.reshape(32,32,n//4,4)*V*V).sum((2,4))],-1)
            gains=[]
            for j in range(32):
                gains.append(gain(physical))
                physical=.75*physical+changes[:,j]
            out=np.clip(p+(V*np.stack(gains,1)[:,:,None,:,None]).reshape(8,1024,n),-1,1)
            eq(out,examples[:,:,:,4].transpose(1,0,2));eq(h[:,:,0].sum(1),np.square(out-y).sum((1,2)))
            eq(physical,a.cv[:,n:])
        else:physical=a.cv[:,n:].copy()
    a.close()
    f,cut=ch.Upper.step(u,Q,Q)
    eq(Us[:,0],f);eq(Us[:,5],cut)
    print('Reproduced top and middle chronology, proposals, gains, scores and sampled physical descents.')
if __name__=='__main__':check()
