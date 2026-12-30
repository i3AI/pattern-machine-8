from pathlib import Path
import sys
import numpy as np
from pm8.interpret import forward,METHODS
BASE=Path(__file__).resolve().parent
SEEDS=range(88000,88012);N=12288;L=4096;WARM=512
DOM=['Springs','Traffic']
def job(i):return SEEDS[i%12],[12,48][i//24],i//12%2
def path(s,n,d):return BASE/'runs'/f'{s}-{n}-{d}.npz'
def read(*args):
    with np.load(path(*args)) as r:return dict(r)
def physical(s,n,d):
    r=np.random.default_rng([s,n,d,80])
    T=2*L+WARM;stream=np.empty((T,n))
    if d==0:
        x=np.zeros(n);v=np.zeros(n)
        f=r.normal(0,.027,(T,n))
        for t in range(T):
            v=.975*v+.19*(np.roll(x,1)+np.roll(x,-1)-2*x)-.03*x+f[t]
            x=x+v;stream[t]=x
        stream+=r.normal(0,.02,(T,n))
    else:
        cars=r.permutation(4*n)<19*n//12
        prob=np.full(4*n,.9);prob[r.integers(48)::48]=.22
        random=r.random((T,4*n))
        for t in range(T):
            move=cars&~np.roll(cars,-1)&(random[t]<prob)
            cars=(cars&~move)|np.roll(move,1)
            stream[t]=(cars.reshape(n,4).sum(1)-2)/2
    return stream[WARM:],r.normal(0,.7,(2*L,n//2))
def inputs(r,d):
    def arrange(a):
        a,b=a[d],a[1-d]
        return np.concatenate([a[:L],b[:L],a[L:]]).T,a.T
    n=r['sites'].shape[-1]//2
    y,z=arrange(r['sites'][:,:,:n]-r['sites'][:,:,n:])
    c,e=arrange(r['noise'])
    return y,c+y,z,e+z
def play(r,d):
    y,c,z,e=inputs(r,d)
    pred,p,dig=forward(y,c)
    iso,_,idig=forward(z,e,True)
    return pred,p,iso[:,0],dig,idig
def record(s,n,d):
    r=dict(zip(['sites','noise'],[np.stack(x) for x in zip(*[physical(s,n,i) for i in range(2)])]))
    pred,p,iso,dig,idig=play(r,d)
    assert np.isfinite(pred).all() and np.isfinite(iso).all()
    r.update(bits=np.packbits(pred>=0,axis=-1),isolated=np.packbits(iso>=0,axis=-1),
             context=np.packbits(p>=0,axis=-1),digest=dig,idigest=idig)
    np.savez_compressed(path(s,n,d),**r)
    print(s,n,d,flush=True)
if __name__=='__main__':record(*job(int(sys.argv[1])))
