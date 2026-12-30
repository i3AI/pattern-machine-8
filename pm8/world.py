import numpy as np
B=1024
COUNT=96
def circ(a):return np.stack((np.cos(a),np.sin(a)),axis=-1)
def make(seed,variant='drift',*,observed_phase=None):
    rng=np.random.default_rng(seed)
    n=COUNT*B+24
    t=np.arange(n)
    def q(n):return np.linalg.qr(rng.normal(size=(n,n)))[0]
    k=(rng.random(n)<1/192).cumsum()
    rates=rng.choice([-1.,1.],size=(n+1,2))[k]
    b=rng.uniform(0,6.28)+np.cumsum(.35*rates[:,0]+rng.normal(0,.42,n))
    s=rng.uniform(0,6.28)+np.cumsum(.09*rates[:,1])
    if observed_phase is not None:
        # Test intervention on the observed dials. Physical truth is scored separately.
        s=np.asarray(observed_phase)
        assert s.shape==(n,)
    c,d=rng.uniform(0,2*np.pi,(2,n))
    x=np.concatenate((circ(np.column_stack([c,c+b,d,d+b+s])),rng.normal(size=(n,4,2))),-1)
    m=x[:,1:3].reshape(n,8).copy()
    # Rotate each signal into a private noise axis. No change of latent dynamics.
    a=(np.clip((t-44*B-317)/(16*B),0,1)*np.pi/2)[:,None]
    if variant=='reverse':
        # Only the second middle sensor reverses, halfway through the sweep.
        back=np.minimum(a,np.pi/2-a)
        a=np.column_stack((a,a,back,back))
        a[t>=72*B+317]=0
    if variant=='static':a*=0
    if variant in ('drift','ordered','forced'):a[t>=72*B+317]=0
    if variant=='smooth':a-=np.clip((t-72*B-317)/(16*B),0,1)[:,None]*np.pi/2
    u,v=m[:,[0,1,4,5]].copy(),m[:,[2,3,6,7]].copy()
    m[:,[0,1,4,5]]=u*np.cos(a)-v*np.sin(a)
    m[:,[2,3,6,7]]=v*np.cos(a)+u*np.sin(a)
    x[:,1:3]=(m@q(8)).reshape(n,2,4)
    x=np.einsum('ntd,tdk->ntk',x,np.stack([q(4) for _ in range(4)]))
    routes=[]
    for j in range(3):
        order=rng.permutation(3)
        idx=(t>=24*B+317).astype(int)+(t>=44*B+317).astype(int)
        idx[t>=72*B+317]=0
        if variant in ('ordered','forced'):idx[:]=0
        routes.append(order[idx])
    distract=[]
    for j in range(3):
        w=4 if j<2 else 2
        z=rng.normal(size=(n,2,w))
        last=np.maximum.accumulate(t*(rng.random(n)<.03))
        z[:,1]=z[last,1]
        distract.append(z)
    def block(j,sl,true):
        r=routes[j][sl]
        allports=np.concatenate((true[:,None],distract[j][sl]),1)
        return allports[np.arange(len(r))[:,None],(np.arange(3)[None,:]-r[:,None])%3]
    return x,routes,block,[circ(b),circ(b+s),circ(s)]
