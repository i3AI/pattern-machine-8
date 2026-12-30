from run import *
from copy import deepcopy
def eq(x,y):np.testing.assert_allclose(x,y,atol=2e-10,rtol=1e-9)
def verify(i):
    n=cfg(i)[1];s=n//4
    assert np.all(long(i,0)!=long(i,1))
    for j in (0,1):
        x,coin,g=pace(i,j);a=x.reshape(-1,s,4)
        gen=rng(i,910+j);H=np.cumprod(np.where(gen.random((len(x)+97,s//2))<np.where(long(i,j),.007,.05),-1.,1.),axis=0)
        early,side,S=prior.design(i)
        for k in range(s):
            late=k%2!=early[k//2];slow=long(i,j)[k//2]
            start=98-int(late)*(97 if slow else 17)
            noise=a[1:,k,2:]*a[:-1,k,:2][:,np.arange(2)^side[k]]*S[k]*H[start:start+len(x)-1,k//2,None]
            assert .69<(noise>0).mean()<.71
            eq(g[4*k:4*k+4],np.array([0,0,1,1])+2*late+4*slow)
    L=16384
    model=System(i);ref=prior.System(i);ref.u=deepcopy(model.trees[4])
    obs=np.empty((L,4,n))
    for l in range(0,L,512):
        idx=slice(l,l+512)
        r=model.a.step(x[idx],coin[idx],np.zeros(n))
        obs[idx]=np.stack((r[:,0],r[:,1],x[idx],r[:,3]),1)
    times=[0,31,32,45,512,8192,L-1];ids=np.full(L,-1,np.int32);ids[times]=np.arange(len(times))
    reg=np.tile(g,(L//512,1)).astype(np.int32)
    records=np.empty((len(times),8,n,11));r0=np.empty((len(times),9,n,15))
    ref.step(obs,reg%4,ids,r0)
    fresh=deepcopy(model)
    trial=deepcopy(model)
    sc,flags,lost,grid,pack=model.step(obs,reg,ids,records)
    eq(r0[:,0,:,:11],records[:,2])
    eq(grid[1:,0],np.cumsum((flags>0).sum(1))//s)
    eq(grid[512:,1],grid[:-512,0])
    alt=obs.copy();alt[:,2][obs[:,3]==0]=.9876;alt[8192:,2]*=-1
    rec2=np.empty_like(records);q=trial.step(alt,reg,ids,rec2)
    eq(flags[:8192],q[1][:8192])
    eq(records[:-1,:,:,4:],rec2[:-1,:,:,4:])
    for l,h in [(0,3584),(3584,7680),(7680,L)]:
        sub=fresh.step(obs[l:h],reg[l//512:h//512],ids[l:h],rec2)
        eq(flags[l:h],sub[1]);eq(sc[l//512:h//512],sub[0]);eq(lost[l//512:h//512],sub[2])
    eq(records,rec2);eq(model.gains,fresh.gains)
    print(n,'pace, prior forecast, clocks, prefix invariance and segmented evaluation checked',flush=True)
if __name__=='__main__':
    for i in range(3):verify(i)
