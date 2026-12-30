from run import *
from numpy.testing import assert_allclose as close,assert_array_equal as equal
from algebra import direction
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('prior',BASE.parent/'108'/'run.py')
prior=module_from_spec(spec);spec.loader.exec_module(prior)
def loss(p,x):return .5*np.sum((p-x[1:])**2)
def manual(x,s,extra):
    m=len(s)//2
    q=s[:,:162].reshape(-1,2,9,9)
    prev=s[:,179:];h=s[:,174]
    values=[]
    for t in range(64):
        u=np.column_stack((x[t],prev[:,1:4],h,np.roll(prev[:,5:],1,axis=0)))
        z=apply(q[:,0],u);z[:,0]=abs(z[:,0])
        h=prev[:,4]
        prev=apply(q[:,1],z)
        prev[:,4]+=extra[t//2,:,2*(t%2):2*(t%2)+2].reshape(2*m)
        values.append(prev[:,0]*s[:,162]+s[:,166])
    return np.array(values)
def check(i):
    k,n=cfg(i)
    x,v=world(i);x=x[:64*5+1];s=start_state(v)
    p,sn,probe,_,_=run(x,s,[3],[0,1,2,3,4,5])
    a,_,_,h=prior.tower(x,s,6,[],np.arange(6))
    equal(a,p);equal(h,sn)
    start=sn[3];b=x[192:257]
    y,snap,_,alt,energy=run(b,insert(start),[0],[1])
    equal(y,p[192:256]);equal(snap[0,:n],sn[4]);equal(alt[0],y);equal(energy,0)
    assert np.max(abs(snap[0,n:,183:]))==0
    X,G=probe[0]
    assert np.all(G[-1]==0)
    close(manual(b,start,0*X),y,atol=2e-14)
    rng=np.random.default_rng(400+i)
    for _ in range(3):
        g=rng.normal(size=X.shape);g/=np.linalg.norm(g)
        f=lambda e:loss(manual(b,start,e*g),b)
        close((f(-1e-5)-f(1e-5))/2e-5,(g*G).sum(),atol=1e-7)
    dirs,parts=learn(k,probe)
    for A in dirs[-1]:
        d,r=direction(A,X,G)
        coeff,grad=coefficient(A,X,G)
        close(coeff.sum(),d,atol=1e-11)
        close(grad,r,atol=1e-11)
        q=insert(start,A)
        live,after,_,replay,_=run(b,q,[0],[1])
        z,_,_,h=prior.tower(b,q,5,[],[1])
        equal(live,z);equal(after,h)
        muted=q.copy();muted[n:,:81].reshape(-1,9,9)[:,:,4:]=0
        equal(replay[0],prior.tower(b,muted,5,[],[])[0])
        def approx(e):
            out=run(b,insert(start,A,e),[],[])[0]
            return (loss(y,b)-loss(out,b))/e**2
        close((4*approx(.0005)-approx(.001))/3,d,atol=4e-5,rtol=1e-5)
    print('Verified delay, pending state, neutral, spare mute, corrections, opening and learner',n,flush=True)
if __name__=='__main__':
    for i in (0,1):check(i)
