from run import *
from copy import deepcopy
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-9)
def verify(i):
    n=cfg(i)[1];s=n//4;L=16384
    x,coin,g=relations(i,0);model=System(i)
    assert set(np.unique(x))=={-1.,1.}
    early,flip,sign=design(i)
    eq(np.where(g[::4]==0)[0],2*np.arange(n//8)+early)
    for j in (0,1):
        data,_,reg=relations(i,j)
        u=data.reshape(-1,s,4)
        H=np.cumprod(np.where(rng(i,710+j).random(len(u)+43)<.02,-1.,1.))
        for a in range(s):
            p=1 if reg[4*a] else 44
            noise=u[1:,a,2:]*u[:-1,a,:2][:,np.arange(2)^flip[a]]*sign[a]*(1-2*j)*H[p:p+len(u)-1,None]
            assert .69<(noise>0).mean()<.71
    obs=np.empty((L,4,n))
    for l in range(0,L,512):
        ix=slice(l,l+512);u=model.a.step(x[ix],coin[ix],np.zeros(n))
        obs[ix]=np.stack([u[:,0],u[:,1],x[ix],u[:,3]],1)
    ids=np.full(L,-1,np.int32);ts=[0,31,32,4096,8241,L-1];ids[ts]=np.arange(len(ts))
    rec=np.zeros((len(ts),9,n,15))
    regions=np.tile(g,(L//512,1)).astype(np.int32)
    alt=deepcopy(model);sc,z,P,R=model.step(obs,regions,ids,rec)
    t,b,y,m=obs.transpose(1,0,2)
    eq(t[1:],np.where(m,y,b)[:-1])
    want=(m*(y-b)).reshape(512,32,s,4).transpose(0,2,3,1)@t.reshape(512,32,s,4).transpose(0,2,1,3)/16
    eq(z,want.reshape(512,-1))
    eq(R,np.where(m,y,b).reshape(512,4,8,s,4).mean(2).transpose(0,2,1,3).reshape(512,-1))
    eq(P[1:,2],z[:-1]);eq(P[16:,7],P[:-16,0]);eq(P[0],0.)
    eq(P[1:,3],.75*P[:-1,3]+.25*z[:-1])
    corrupt=obs.copy();corrupt[:,2][m==0]=.123
    corrupt[8241:,2]*=-1
    r2=np.zeros_like(rec)
    pa=alt.step(corrupt,regions,ids,r2)[2]
    eq(pa[:258],P[:258])
    eq(rec[:-1,:,:,4:11],r2[:-1,:,:,4:11])
    for h,time0 in enumerate(ts):
        eq(rec[h,:,:,7:11].reshape(9,-1),P[time0//32])
        eq(rec[h,0,:,11:].ravel(),z[time0//32])
    print(n,'generator, timing, measurements, last, stale, smooth and future invariance')
if __name__=='__main__':
    for i in range(3):verify(i)
