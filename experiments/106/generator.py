from run import *
for i in range(24):
    k,n=cfg(i)
    x,start=world(i);sp,lab,times=queries(i,x)
    b,r,d,w,slot=sp.T
    assert np.all(b-times[slot]==np.maximum(w,d)+2)
    assert np.all(b%64%16==12)
    assert np.all(np.isin(b//64,np.concatenate([np.r_[a:a+8,h-32:h] for a,h in zip(CUT[:-1:2],CUT[1::2])])))
    assert len(sp)==480*n//16 and len(np.unique(sp,axis=0))==len(sp)
    for j in range(3):
        a,h=64*CUT[2*j:2*j+2]
        t=np.arange(a+10,h-1)
        for r0 in range(n//16):
            e=16*r0+16
            dist=4 if r0%2==0 else 8
            lag=4 if (r0+k+j)%2==0 else 8
            g=np.random.default_rng([97000+k,r0,j*2])
            g.choice([-1.,1.],(h-a+20,16))
            noise=np.where(g.random((h-a,2))<.1,-1,1)[10:-1]
            pol=np.random.default_rng([97000+k,r0,20]).choice([-1.,1.],2)
            src=x[t-dist-2,e-dist+(x[t-lag-2,e-2]<0)]
            actual=x[(t+1)[:,None],[e%n,e-10]]
            assert np.array_equal(actual,noise*pol*np.stack([src,x[t-2,e-12]],axis=1))
            keep=(b>=a)&(b<h)&(r==r0)
            assert keep.sum()==160 and np.all(w[keep]==lag) and np.all(d[keep]==dist)
            assert np.array_equal(lab[keep,3],actual[b[keep]-a-10,0])
            assert np.array_equal(np.where(lab[keep,2]>0,lab[keep,0],lab[keep,1]),src[b[keep]-a-10])
            assert np.all(lab[keep,4]==pol[0])
print('Verified 24 streams, cue timing, intervention labels and short targets')
