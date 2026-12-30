"""Reconstruct actual early frames against 130 and evaluate issued costs with separate arithmetic."""
from precheck import *
def check():
    i=0;n=16;s=n//4;sys0=System(i)
    ref=prior.System(i);ref.u=deepcopy(sys0.trees[2])
    g=np.tile(np.arange(n)//4,(32,1)).astype(np.int32)
    reg=g.copy()
    x,coin,_=split(i,0)
    S=np.zeros((8,s));E=np.zeros_like(S)
    for begin in [0,16384,32768]:
        obs=np.empty((16384,4,n))
        for l in range(0,len(obs),512):
            sl=slice(l+begin,l+begin+512)
            r=sys0.a.step(x[sl],coin[sl],np.zeros(n))
            obs[l:l+512]=np.stack((r[:,0],r[:,1],x[sl],r[:,3]),1)
        ids=np.arange(len(obs),dtype=np.int32);samples=np.empty((len(obs),8,n,15))
        score,z,P,raw=sys0.step(obs,reg,ids,samples)
        original=np.empty((len(obs),9,n,15));score0,z0,P0,_=ref.step(obs,reg,ids,original)
        eq(original[:,[0,1,8]],samples[:,[2,1,7]]);eq(score[:,[2,1,7]],score0[:,[0,1,8]])
        eq(z,z0)
        sums=np.zeros_like(score)
        for t in range(len(z)):
            sl=slice(32*t,32*t+32)
            a,p,y,b=obs[sl].transpose(1,0,2)
            gain=np.clip(np.divide(S,E,where=E>0,out=np.zeros_like(S)),0,4)
            delta=np.einsum('msij,tsj->tmsi',P[t].reshape(8,s,4,4),a.reshape(32,s,4))/2
            f=np.clip(p[:,None]+(gain[None,:,:,None]*delta).reshape(32,8,n),-1,1)
            eq(f,samples[sl,:,:,4]);res=(f-y[:,None])**2
            S=.75*S+np.einsum('tsi,tmsi->ms',(b*(y-p)).reshape(32,s,4),delta)
            E=.75*E+np.einsum('tsi,tmsi->ms',b.reshape(32,s,4),delta**2)
            for h in range(s):
                j=g[0]==h
                e0=res[:,:,j].sum((0,2));e1=(res*(1-b[:,None]))[:,:,j].sum((0,2))
                e2=((P[t]-z[t])**2).reshape(8,s,16)[:,h].mean(1)*128
                sums[t//16,:,h]+=np.stack((e0,e1,e2,np.full(8,128)),1)
        eq(score,sums)
    print('Original 130, calibrated predictions and direct costs match for three frames')
if __name__=='__main__':check()
