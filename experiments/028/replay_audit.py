"""Independent dense NumPy implementation of the last decision for each address."""
import numpy as np
from run import SEEDS,params
from score import CELLS,load
from pm8.stream import code,keys
from verify import close,same


def audit(s,cell):
    a=load(s,*cell)
    b=a['bounds'][0]
    tick=np.arange(b)
    block=(b-1)//1024*1024
    state=a['log'][:b]
    alarm=int(state[-1,2])
    assert alarm>0
    slot=state[:,0].astype(int)
    matched=state[:,1]>0
    samples=a['x'][a['times'][:b]]
    d=samples.shape[1]
    init,_,table=params(s,d)
    key=keys(samples,tick,1).astype(int)+32
    six=np.bitwise_xor.reduce(table[:,np.arange(4*d),key],axis=2).T
    h=np.zeros((b,128))
    for i in range(5,11):
        for v in six[:-i].T:
            h[tick[i:],v%128]+=np.where(v>=128,-1,1)
    h/=np.maximum(1,np.linalg.norm(h,axis=1,keepdims=True))
    start=init[:128]
    reset=init[128:].reshape(128,d,2)
    u,w=start.copy(),reset.copy()
    second,other=start.copy(),reset.copy()
    local=a['content'][:b,8].astype(float)
    y=code(np.diff(samples,axis=0))*.25
    last=np.full(128,-1)
    for i in range(block):
        if i==alarm-1024:
            archive,ref=u.copy(),w.copy()
        j=slot[i]
        if not matched[i]:
            w[j]=other[j]=reset[j]
            last[j]=i
            continue
        for sender,reader in ([(u,w),(second,other)] if i>=alarm else [(u,w)]):
            z=h[i]@sender
            err=np.clip((y[i]-local[i])/4-reader[j]@z,-1,1)
            sender+=.12*np.outer(h[i],reader[j].T@err)/max(1,np.square(reader[j]).sum())
            reader[j]+=.12*np.outer(err,z)/max(1,z@z)
            np.clip(sender,-2,2,out=sender)
            np.clip(reader[j],-2,2,out=reader[j])
    def cost(ids,U,W):
        out=local[ids]+4*np.einsum('ijk,ik->ij',W[slot[ids]],h[ids]@U)
        return np.square(y[ids]-out).sum(1)
    counts=[]
    gains=[]
    for end,U,W in [(alarm-1024,archive,ref),(block,second,other)]:
        ix=np.arange(end-4096,end)
        ids=ix[matched[ix]&(ix>last[slot[ix]])]
        diff=cost(ids,u,w)-cost(ids,U,W)
        energy=np.bincount(slot[ids],weights=np.square(y[ids]).sum(1),minlength=128)
        counts.append(np.bincount(slot[ids],minlength=128))
        gains.append(np.bincount(slot[ids],weights=diff,minlength=128)/np.maximum(1,energy))
    active=(counts[0]>=8)&(counts[1]>=8)&((gains[0]+gains[1])>.2)
    for i in range(block,b):
        j=slot[i]
        if not matched[i]:
            active[j]=False
            for v in counts+gains:v[j]=0
        same(active.sum(),state[i,13])
        same(active[j],bool(state[i,6]))
        for k in (0,1):
            close(gains[k][j],state[i,10+k],2e-5)
            same(counts[k][j],state[i,8+k])


if __name__=='__main__':
    for cell in CELLS:audit(SEEDS[0],cell)
    print('Final gate reconstructed from raw histories for seed 82800 in all conditions.')
