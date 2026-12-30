"""Independent comparisons for two whole 512-step upper frames at width 16."""
from precheck import *
def check():
    i=0;n=16;sys0=System(i)
    x,coin,g=relations(i,0)
    W=np.zeros((4*n,4*n));V=np.zeros_like(W)
    v=np.zeros((4*n,));S=np.zeros((9,4));E=np.zeros_like(S)
    for begin in [0,16384]:
        obs=np.empty((16384,4,n))
        for l in range(0,len(obs),512):
            sl=slice(l+begin,l+begin+512)
            r=sys0.a.step(x[sl],coin[sl],np.zeros(n))
            obs[l:l+512]=np.stack((r[:,0],r[:,1],x[sl],r[:,3]),1)
        ids=np.arange(len(obs),dtype=np.int32);samples=np.empty((len(obs),9,n,15))
        score,z,P,raw=sys0.step(obs,np.tile(g,(32,1)).astype(np.int32),ids,samples)
        sums=np.zeros_like(score)
        for t in range(len(z)):
            mask=np.arange(64)//16
            eq(V@v,P[t,4]);eq(W@v,P[t,5])
            den=1+np.bincount(mask,weights=v*v)
            V+=.5*np.outer(z[t]-V@v,v/den[mask])*(mask[:,None]==mask)
            W+=.5*np.outer(z[t]-W@v,v)/(1+v@v)
            v=z[t]
            sl=slice(32*t,32*t+32)
            a,p,y,b=obs[sl].transpose(1,0,2)
            gain=np.clip(np.divide(S,E,where=E>0,out=np.zeros_like(S)),0,4)
            delta=np.einsum('msij,tsj->tmsi',P[t].reshape(9,4,4,4),a.reshape(32,4,4))/2
            f=np.clip(p[:,None]+(gain[None,:,:,None]*delta).reshape(32,9,n),-1,1)
            eq(f,samples[sl,:,:,4]);res=(f-y[:,None])**2
            S=.75*S+np.einsum('tsi,tmsi->ms',(b*(y-p)).reshape(32,4,4),delta)
            E=.75*E+np.einsum('tsi,tmsi->ms',b.reshape(32,4,4),delta**2)
            for h in range(4):
                j=g==h
                e0=res[:,:,j].sum((0,2));e1=(res*(1-b[:,None]))[:,:,j].sum((0,2))
                e2=((P[t]-v)**2).reshape(9,4,16)[:,j[::4] if h%2==0 else j[2::4]].sum((1,2))*4
                sums[t//16,:,h]+=np.stack((e0,e1,e2,np.full(9,j.sum()*32)),1)
        eq(score,sums)
    print('Dense and private maps, reliability fits and direct errors agree over 32768 ticks')
if __name__=='__main__':check()
