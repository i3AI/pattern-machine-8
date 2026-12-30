from score import *
from precheck import close
def independent(i):
    k,n=cfg(i)
    a=load(i)
    assert a['maps'].shape==(2,480,n//16,16,24)
    m=a['maps'].reshape(2,-1,16,12,2)
    close(np.sum(m**2,-1),1,rtol=1e-14)
    init=angles(i,0).reshape(n//16,16,12,2)
    close(m[1,:n//16],init,atol=1e-14)
    start=a['times'][a['spec'][:n//16,4]]
    fresh=a['first'].reshape(-1,16)>=start[:,None]
    close(m[0,:n//16][fresh],init[fresh],atol=1e-14)
    # Verify measured impulse energies by convolution instead of state updates.
    C=m[:,::73].reshape(-1,4,3,2)[...,0]
    ef=[]
    for row in C:
        energy=[]
        for v in row:
            impulse=np.ones(1)
            for c in v:
                impulse=np.convolve(impulse,[c,1-c*c,-c*(1-c*c),c*c*(1-c*c)])[:4]
            energy.append(impulse@impulse)
        ef.append(np.mean(energy))
    close(cells(m[:,::73]).flatten(),ef)
    z=detail(i,a)
    b,r,d,w,s=a['spec'].T
    x,y,c,actual,pol=a['label'].T
    target=pol[:,None]*np.where(pairs[:,2]>0,pairs[:,0],pairs[:,1])
    factors=np.array([[u*v,v*t] for u,t,v in pairs],float)
    def projected(which):
        live=a['cases'][:,:,which]
        rem=live-(live@np.linalg.pinv(factors.T))@factors.T
        def cost(t):return (.9*(t-target)**2+.1*(t+target)**2).mean(-1)
        return cost(rem)-cost(live)
    effect=projected(slice(0,8))
    drop=effect[[0,5]]-projected(slice(8,16))[[0,5]]
    assert abs(effect[7]).max()<1e-13
    ok=d==w
    slopes=a['cases'][:,ok,16:]
    rew=np.zeros_like(effect)
    for goal in [-1,1]:
        for tie in (0,1):
            addr=np.where(abs(slopes[...,0])==abs(slopes[...,1]),tie,abs(slopes).argmax(-1))
            for coin in (-1,1):
                actions_for_goal=np.where(slopes==0,coin,goal*np.sign(slopes))
                u=np.where(addr==0,actions_for_goal[...,0],x[ok])
                v=np.where(addr==1,actions_for_goal[...,1],y[ok])
                ans=np.where(c[ok]>0,u,v)*actual[ok]*np.where(c[ok]>0,x[ok],y[ok])
                rew[:,ok]+=.125*(ans==goal)
    close(rew[:,ok],actions(a)[:,ok])
    weights=np.zeros((NB,n))
    for dist in (4,8):
        for lag in (4,8):
            sel=(d==dist)&(w==lag)
            out=[];replaced=[];hit=[]
            stages=[g for g in range(3) if any(sel & (b>=CUT[g*2]*64)&(b<CUT[g*2+1]*64))]
            for g in stages:
                end=CUT[g*2+1]
                late=sel&(b>=64*(end-32))&(b<64*end)
                out.append(effect[:,late].mean(1))
                replaced.append(drop[:,late].mean(1))
                hit.append(rew[:,late].mean(1))
                for r0 in np.unique(r[late]):
                    if lag==8:
                        weights[end-32:end,(r0*16+16)%n]=1/(len(stages)*2*(n//32)*2047)
            u=z[f'{dist}/{lag} late']
            close(u['I'],np.mean(out,0),atol=1e-13)
            close(u['drop'],np.mean(replaced,0),atol=1e-13)
            if dist==lag:close(u['action'],np.mean(hit,0))
    losses=(a['loss']*weights).sum((1,2))
    close(losses,z['w8 late']['loss'])
    return losses
def check():
    z=json.loads((BASE/'summary.json').read_text())
    pick=np.random.default_rng(916).choice(12,(20000,12),replace=True)
    def verify(est,q):
        t=np.quantile(est[pick].mean(1),[.025,.975])
        close([np.mean(est),*t],[q[k] for k in ('mean','lo','hi')],atol=1e-13)
        close(est,q['values'],atol=1e-13)
    allv=[]
    for r,nm in enumerate(['small','large']):
        v=np.stack([independent(i) for i in range(r,24,2)])
        allv.append(v)
        for m,col in enumerate(v.T):
            verify(col,z[nm]['w8 late']['loss'][m])
            verify(col-v[:,0],z[nm]['w8 late']['loss gain'][m])
        verify(v[:,6]-v[:,5],z[nm]['w8 late']['loss joint'][0])
    for m,col in enumerate((allv[1]-allv[0]).T):verify(col,z['change']['w8 late']['loss'][m])
    print('Verified 24 primary estimates, paired intervals, impulse energies, interventions and actions')
if __name__=='__main__':check()
