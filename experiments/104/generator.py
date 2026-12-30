import numpy as np
from run import *
def check(i):
    k,n=cfg(i)
    x,_=world(i)
    for j,d in [(0,4),(2,8),(4,4)]:
        l,h=B*CUT[j:j+2];s=h-l
        t=np.arange(l+d+2,h-1)
        for a in range(0,n,16):
            r=np.random.default_rng([95000+k,a//16,j])
            r.choice([-1.,1.],(s+20,16))
            flips=np.where(r.random((s,2))<.1,-1,1)
            pol=np.random.default_rng([95000+k,a//16,20]).choice([-1.,1.],2)
            v=(a+16)%n
            far=np.where(x[t-(2 if j==2 else d+2),v-2]>0,x[t-d-2,v-d],x[t-d-1-int(j!=2),v-d+1])
            np.testing.assert_array_equal(x[t+1,v],far*pol[0]*flips[t-l,0])
            np.testing.assert_array_equal(x[t+1,a+6],x[t-2,a+4]*pol[1]*flips[t-l,1])
    print('Validated generator',i,flush=True)
if __name__=='__main__':
    for i in range(36):check(i)
