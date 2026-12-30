from pathlib import Path
import ctypes as ct
import numpy as np
import hashlib,sys,time
BASE=Path(__file__).resolve().parent
NAMES=['Live','Shuffle','Fixed','Raw','Pool','Private','NoPrior','NoTrace']
SIZES=[8,32,128]
DOM=['Text','Ink']
L=8192
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'

def streams(k):
    with np.load(SOURCE) as src:
        return [2.*np.unpackbits(src['text'][k,:,None],axis=-1)-1,src['ink'][k]/127.5-1]
def experience(k,order):
    src=streams(k)
    return np.concatenate([src[d][j:j+L] for j in (0,L) for d in (order,1-order)])
def settings(k,n):
    r=np.random.default_rng([89400+k,n])
    channels=np.arange(8)
    edges=np.array([r.choice(channels[channels!=i%8],4,replace=False) for i in range(n)])
    edges+=8*r.integers(n//8,size=(n,4))
    v=r.normal(0,.35,(n,3))+[1.,0.,0.]
    noise=r.normal(size=(512,n,3))
    a=np.arange(n)
    def derange():
        while True:
            z=r.permutation(n)
            if (z!=a).all():return z
    return edges.astype('i'),v,noise,np.array([derange() for _ in range(512)],'i')
def run(mode,x,config):
    n=len(config[0])
    f=ct.CDLL(str(BASE/'population.so')).population
    f.restype=None
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*8
    loss=np.empty((len(x)-1,2))
    samples=np.empty_like(loss)
    log=np.empty(((len(x)+63)//64,n,5)) if not mode else np.empty(0)
    arrays=(x,*config,loss,samples,log)
    assert all(z.flags.c_contiguous for z in arrays)
    f(n,len(x),mode,*(z.ctypes.data for z in arrays))
    assert all(np.isfinite(z).all() for z in (loss,samples,log))
    return loss,samples,log
def path(k,n):return BASE/'runs'/f'{k:02d}-{n}.npz'
def load(k,n):
    with np.load(path(k,n)) as a:return dict(a)
def job(k,n):
    start=time.monotonic()
    c=settings(k,n)
    records=dict(edge=c[0],init=c[1])
    for d in range(2):
        x=experience(k,d)
        results=[run(m,x,c) for m in range(len(NAMES))]
        records[f'loss{d}']=np.stack([r[0] for r in results]).astype('f')
        records[f'log{d}']=results[0][2].astype('f')
        records[f'ex{d}']=np.stack([r[1] for r in results]).astype('f')
        records[f'solo{d}']=run(0,streams(k)[d],c)[0].astype('f')
    np.savez_compressed(path(k,n),**records)
    print(k,n,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i//3,SIZES[i%3])
