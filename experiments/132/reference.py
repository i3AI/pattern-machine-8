"""Independent release and prediction check with dense records for the first two chunks of Pace."""
from precheck import *
def check():
    i=0;n=16;s=4;L=32768
    model=System(i);fixed=deepcopy(model.trees[0])
    data,coin,g=pace(i,0);obs=np.empty((L,4,n))
    for l in range(0,L,512):
        sl=slice(l,l+512);u=model.a.step(data[sl],coin[sl],np.zeros(n))
        obs[sl]=np.stack((u[:,0],u[:,1],data[sl],u[:,3]),1)
    ids=np.arange(L,dtype=np.int32);samples=np.empty((L,8,n,11))
    reg=np.tile(g,(L//512,1)).astype(np.int32)
    scores=[];marks=[];messages=[[] for _ in range(4)]
    for l in range(0,L,16384):
        sl=slice(l,l+16384)
        sc,flags,lost,grid,z=model.step(obs[sl],reg,ids[sl],samples)
        scores.append(sc);marks.append(flags)
        for j in range(4):messages[j].append(z[j,:grid[-1,int(j==3)]])
    x,p,y,b=obs.transpose(1,0,2)
    D=2*((y-p)*b).reshape(L,s,4,1)*x.reshape(L,s,1,4)
    D=D.reshape(L,s,16)
    fires=np.zeros((L,s),int)
    # Check each emitted boundary by explicit sums over the preceding segment.
    for site in range(s):
        l=0
        while l<L:
            h=min(l+128,L);delta=D[l:h,site]
            strength=(delta.cumsum(0)**2).sum(1);energy=(delta**2).sum(1).cumsum()
            ix=np.flatnonzero((np.arange(h-l)>=7)&(strength>1.75*energy))
            if len(ix):h=l+ix[0]+1;fires[h-1,site]=1
            elif h-l==128:fires[h-1,site]=2
            l=h
    eq(fires,np.vstack(marks))
    releases=np.diff(np.r_[0,(fires>0).sum(1).cumsum()//s]).astype(bool)
    lag=np.zeros_like(fires);lag[512:]=fires[:-512]
    Y=np.repeat(releases[:,None],s,axis=1)
    fixed_releases=np.arange(L)%32==31
    for j,(close,k) in enumerate([(fires,0),(Y,3),(np.roll(fires,-1,axis=1),4),(lag,5),(np.repeat(fixed_releases[:,None],s,1),2)]):
        steps=np.diff(np.r_[0,(close>0).sum(1).cumsum()//s]).astype(bool)
        msg=np.zeros_like(D)
        for site in range(s):
            a=0
            for t in np.flatnonzero(close[:,site]):
                msg[t,site]=D[a:t+1,site].mean(0);a=t+1
            q=np.maximum.accumulate(np.where(close[:,site],np.arange(L),0))
            msg[:,site]=msg[q,site]
        if j==0:eq(samples[1:,6,:,7:].reshape(L-1,s,16),msg[:-1])
        rows=msg[steps].reshape(-1,4*n)
        if j<4:eq(rows,np.vstack(messages[j]))
        u=deepcopy(fixed);forecasts=[];cutout=[]
        # Pad only the final tail after real labels, use the original 130 computation.
        for l in range(0,len(rows)+1,512):
            block=np.zeros((512,4*n));part=rows[l:l+512];block[:len(part)]=part
            f,c=u.step(block,block);forecasts.append(f);cutout.append(c)
        idx=np.r_[0,steps.cumsum()[:-1]]
        eq(samples[:,k,:,7:].reshape(L,-1),np.vstack(forecasts)[idx])
        if j==0:eq(samples[:,7,:,7:].reshape(L,-1),np.vstack(cutout)[idx])
    S=np.zeros((8,s));E=np.zeros_like(S);totals=np.zeros_like(np.vstack(scores))
    for l in range(0,L,32):
        sl=slice(l,l+32)
        mat=samples[sl,:,:,7:].reshape(32,8,s,4,4)
        v=np.einsum('tmsij,tsj->tmsi',mat,x[sl].reshape(32,s,4))/2
        gain=np.clip(np.divide(S,E,where=E>0,out=np.zeros_like(S)),0,4)
        f=np.clip(p[sl,None]+(v*gain[None,:,:,None]).reshape(32,8,n),-1,1)
        eq(f,samples[sl,:,:,4])
        S=.75*S+np.einsum('tsi,tmsi->ms',((y[sl]-p[sl])*b[sl]).reshape(32,s,4),v)
        E=.75*E+np.einsum('tsi,tmsi->ms',b[sl].reshape(32,s,4),v*v)
        for h in np.unique(g):
            ix=g==h;loss=(f-y[sl,None])**2
            terms=[loss,loss*(1-b[sl,None]),(f-p[sl,None])**2,np.ones_like(loss)]
            totals[l//512,:,h]+=np.stack([v[:,:,ix].sum((0,2)) for v in terms],1)
    eq(totals,np.vstack(scores))
    print('Independent event boundaries, emitted reports, clock, gains, forecasts and all costs match.')
if __name__=='__main__':check()
