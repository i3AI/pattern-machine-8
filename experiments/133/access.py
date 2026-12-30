"""Reconstruct exposure and chance/privileged access from saved side identity and original random draws."""
from precheck import *
for i in range(36):
    a=load(i);s=a['score'];t=cut(i)//512;n=cfg(i)[1]
    for many,j in enumerate((4,7)):
        ix=slice(t[j],t[j+1]);g=a['regions'][j];side=a['side'][many]
        L=len(side);coins=rng(i,820+many).random((L,n//2))
        first=coins<.5
        eq(a['picks'][ix,4],first.reshape(-1,512,n//2).sum(1))
        for m in (4,6):
            right=coins[:-1,::2]>=(.5 if m==4 else np.where(side[1:],.25,.75))
            hit=np.vstack((np.zeros((1,n//4)),right==side[1:]))
            for group in (1,3):
                expected=2*hit[:,g[2::4]==group].sum(1).reshape(-1,512).sum(1)
                eq(s[ix,m,group,4],expected)
        k=slice(6*j,6*j+6);u=a['time'][k]-t[j]*512
        eq(a['wires'][k,1::4],side[np.minimum(u+1,L-1)])
print('Checked chance and privileged access separately in every job.')
