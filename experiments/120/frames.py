"""Independent algebra and intervention checks for 120, before stream trials."""
import numpy as np

def choose(old, candidate, method):
    """Choose row coordinates in a prescribed plane. Arrays end in (2,4)."""
    overlap=old@candidate.swapaxes(-1,-2)
    if method=='Align':
        left,_,right=np.linalg.svd(overlap)
        return left@right@candidate
    if method=='Match':
        mass=np.abs(overlap)
        flip=mass[...,0,1]+mass[...,1,0]>mass[...,0,0]+mass[...,1,1]
        candidate=np.where(flip[...,None,None],candidate[...,::-1,:],candidate)
    elif method!='Sign':
        raise ValueError(method)
    return np.where((old*candidate).sum(-1,keepdims=True)<0,-candidate,candidate)

def check():
    rng=np.random.default_rng(452)
    def frames(n):
        q=np.linalg.qr(rng.normal(size=(2048,n,n)))[0]
        # Independently include reflections, which plain QR need not sample.
        return q*rng.choice([-1,1],size=(2048,n,1))
    def equal(a,b):np.testing.assert_allclose(a,b,atol=2e-12,rtol=2e-12)
    old=frames(4)[:,:2];new=frames(4)[:,:2];rot=frames(2)
    assert set(np.sign(np.linalg.det(rot)))=={-1.,1.}
    equal(choose(old,rot@old,'Align'),old)
    best=choose(old,new,'Align')
    equal(best,choose(old,rot@new,'Align'))
    def err(a):return ((a-old)**2).sum((-1,-2))
    for m in ('Sign','Match','Align'):
        chosen=choose(old,new,m)
        equal(chosen.transpose(0,2,1)@chosen,new.transpose(0,2,1)@new)
        assert (err(best)<=err(chosen)+2e-12).all()
    # Closed form over both components of O(2).
    cross=old@new.transpose(0,2,1)
    a,b,c,d=cross.reshape(-1,4).T
    gain=np.maximum(np.hypot(a+d,b-c),np.hypot(a-d,b+c))
    equal(err(best),4-2*gain)
    # Intervene only on current columns. Bias, history and right input stay live.
    X=rng.normal(size=(2048,9,1));W=rng.normal(size=(2048,4,9))
    R=np.array([[0.,-1.],[1.,0.]])
    Y=X.copy();Y[:,:2]=R@X[:,:2]
    V=W.copy();V[:,:,:2]=W[:,:,:2]@R.T
    equal(V@Y,W@X)
    print('2048 planes, both determinant signs, optimality and compensated forecasts verified')
if __name__=='__main__':check()
