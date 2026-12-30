"""Physical replay plus independent causal fits on the archived trajectory."""
from score import *
def eq(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=2e-8)
def verify_stream(r,s,n,d):
    total=2*L+WARM
    for tag in (0,1):
        rng=np.random.default_rng([s,n,tag,80])
        if not tag:
            x=np.zeros(n);v=x.copy();drive=rng.normal(0,.027,(total,n))
            noise=rng.normal(0,.02,(total,n));raw=[]
            for j in range(total):
                v=.975*v+.19*(np.roll(x,1)+np.roll(x,-1)-2*x)-.03*x+drive[j]
                x=x+v;raw.append(x+noise[j])
        else:
            cars=np.flatnonzero(rng.permutation(4*n)<19*n//12)
            p=rng.integers(48);raw=[]
            for u in rng.random((total,4*n)):
                allowed=np.ones(4*n,bool);allowed[cars]=False
                step=allowed[(cars+1)%(4*n)]&(u[cars]<np.where(cars%48==p,.22,.9))
                cars=(cars+step)%(4*n)
                raw.append((np.bincount(cars//4,minlength=n)-2)*.5)
        eq(raw[WARM:],r['sites'][tag]);eq(rng.normal(0,.7,(2*L,n//2)),r['noise'][tag])
    def seq(a):return np.vstack((a[d,:L],a[1-d,:L],a[d,L:]))
    def diff(a):return (a[:,:n//2]-a[:,n//2:]).T
    y=diff(seq(r['sites']));z=diff(r['sites'][d])
    return y,y+seq(r['noise']).T,z,z+r['noise'][d].T

def neighborhood(v):
    m=v.shape[0]
    both=np.vstack([v,-v])
    return both[(np.arange(m)[:,None]+np.arange(-1,2))%(2*m)].transpose(0,2,1)
def solve(g):
    n=g.shape[-1]-1
    if n<1:raise ValueError
    a=np.linalg.cholesky(g[:,:n,:n]+np.eye(n))
    return np.linalg.solve(a.transpose(0,2,1),np.linalg.solve(a,g[:,:n,n:]))[:,:,0]
def learn(g,x,y):
    z=np.concatenate([x,y[:,:,None]],2)
    return g*.8+z.transpose(0,2,1)@z
def dot(x,w):return np.einsum('mbd,md->mb',x,w)
def expand(x,a):
    return np.stack([x,x*a,x*a**2],-1)
def verify_fit(y,c,pred,prior,short=False):
    m,n=y.shape
    h=neighborhood(np.pad(y,((0,0),(4,0))))
    count=1 if short else 9
    gram=lambda k:np.zeros((m,k+1,k+1))
    upper=gram(12);local=[gram(k) for k in [6,3,3,6,6,2,39,17][:min(8,count)]]
    nxt=[gram(15) for i in range(count)]
    last=None
    for t in range(0,n,64):
        j=np.arange(t,t+64);d=y[:,j];a=np.abs(d);q=c[:,j]
        hist=np.concatenate([h[:,j+k] for k in (3,2,1,0)],2)
        u=solve(upper);w=list(map(solve,local));v=list(map(solve,nxt))
        if t==L:old=u,w[0],v[0]
        p=dot(hist,u)
        if prior is not None:eq(p,prior[:,j])
        e=expand(q,a);b=expand(p,a)
        def cat(*items):return np.concatenate(items,2)
        cols=[cat(e,b)]
        if not short:
            lastown=expand(hist[:,:,1],a)
            cols.extend([e,b,cat(e,expand(p[(np.arange(m)+m//2)%m],a)),cat(e,lastown),
                    np.stack((q,p),2),cat(e,*[expand(x,a) for x in hist.transpose(2,0,1)]),cat(e,hist,lastown[:,:,1:])])
        obs=pred[0,:count,:,t:t+64]
        for i,x in enumerate(cols):
            eq(np.clip(dot(x,w[i]),-a,a),obs[i])
            local[i]=learn(local[i],x,d)
        upper=learn(upper,hist,d)
        if not short:
            eq(obs[8],d)
            eq(pred[:,9,:,t:t+64],np.stack([hist[:,:,1]]*2))
            if t>=L:
                fo=np.clip(dot(cat(e,expand(dot(hist,old[0]),a)),old[1]),-a,a)
                eq(fo,pred[0,10,:,t:t+64])
                eq(dot(cat(hist,neighborhood(fo)),old[2]),pred[1,10,:,t:t+64])
        rows=[cat(hist,neighborhood(signal)) for signal in obs]
        for i,x in enumerate(rows):
            eq(dot(x,v[i]),pred[1,i,:,t:t+64])
            # teach from index t-1 through t+62 only, on corresponding outcomes t ... t+63
            a0=x[:,:63] if last is None else np.concatenate([last[i],x[:,:63]],axis=1)
            nxt[i]=learn(nxt[i],a0,d[:,1 if last is None else 0:])
        last=[x[:,-1:] for x in rows]

def audit(s,n,d):
    r=read(s,n,d)
    y,c,z,e=verify_stream(r,s,n,d)
    for a,b in zip((y,c,z,e),inputs(r,d)):eq(a,b)
    pred,p,iso,dig,idig=play(r,d)
    eq(pred[:,0,:,:L],iso[:,:,:L]);eq(r['digest'],dig);eq(r['idigest'],idig)
    verify_fit(y,c,pred,p);verify_fit(z,e,iso[:,None],None,True)
    print('verified',s,n,d,flush=True)
if __name__=='__main__':audit(*job(int(sys.argv[1])))
