"""Keep every choice and fitted weight. Check regenerated teaching arrays by digest."""
from run import *
from pm8.reconsider import code
def restore(s,k,d,src):
    with np.load(src) as v:raw=dict(v)
    sha=raw.pop('teaching_sha')
    a,q,r,comp,desc=prepare(s,k,d)
    u,_,sensor,*_=old.base.experience(a)
    t=12*np.arange(1,N+1);g=statistics(u[None],sensor[None])[0]
    center=encode(g,np.maximum(t-16,0),np.minimum(t+16,T))
    target=desc[1][:3].copy()
    for b,states in enumerate(desc[4]):
        sl=slice(64*b,64*b+64)
        for i in [0,1]:target[i,sl]=code(center[sl],states[i])
    target[2]=desc[0][1]
    assert np.array_equal(digest(center,target),sha)
    return dict(raw,target=target,center=center)
def jobfile(mode,i):
    args=job(i)
    full,src=[BASE/d/path(*args).name for d in ('diagnostic','portable')]
    if mode=='pack':
        src.parent.mkdir(exist_ok=True)
        with np.load(full) as data:v=dict(data)
        sha=digest(v.pop('center'),v.pop('target'))
        np.savez_compressed(src,teaching_sha=sha,**v)
        payload=restore(*args,src)
        with np.load(full) as data:
            assert set(data)==set(payload) and all(np.array_equal(data[n],payload[n]) for n in data)
    elif mode=='restore':
        full.parent.mkdir(exist_ok=True)
        np.savez_compressed(full,**restore(*args,src))
    else:raise ValueError(mode)
if __name__=='__main__':jobfile(sys.argv[1],int(sys.argv[2]))
