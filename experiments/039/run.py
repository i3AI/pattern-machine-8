from pathlib import Path
import numpy as np
from pm8.partial import Sparse
from pm8.raw import History
from pm8.affiliation import dot,sensitivity

BASE=Path(__file__).resolve().parent
SEEDS=range(83900,83920)
CASES=['Springs','Traffic']
ORDERS=['Ordered','Shuffle']
METHODS=['Prior','Late','Old','Local','Copy','Mean','Direct','Long','Wide','Current','Revised']
END=[0,1,2,3,8,9,10,11]
B=4096
N=4*B
WARM=512


def physical(seeds,case):
    n=len(seeds)
    rng=[np.random.default_rng([s,39,CASES.index(case)]) for s in seeds]
    pos=np.empty((n,N,12))
    steps=range(-WARM,N)
    if case=='Springs':
        drives=np.stack([r.normal(0,.027,(N+WARM,12)) for r in rng])
        noise=np.stack([r.normal(0,.02,(N,12)) for r in rng])
        u=np.zeros((n,12))
        v=np.zeros_like(u)
        for t in steps:
            k=.08 if B<=t<3*B else .19
            v=.975*v+k*(np.roll(u,1,1)+np.roll(u,-1,1)-2*u)-.03*u+drives[:,t+WARM]
            u=u+v
            if t>=0:pos[:,t]=u
        return [dict(raw=pos[i]+noise[i],position=pos[i]) for i in range(n)]
    site=np.array([r.integers(48) for r in rng])
    cars=np.stack([r.permutation(48)<19 for r in rng])
    history=np.empty((n,N,48),bool)
    # Generate in blocks to keep transient road noise out of the archive.
    for t in steps:
        if t%512==0:draws=np.stack([r.random((512,48)) for r in rng])
        limit=np.full((n,48),.9)
        limit[np.arange(n),(site+24*int(B<=t<3*B))%48]=.22
        move=cars&~np.roll(cars,-1,1)&(draws[:,t%512]<limit)
        cars=(cars&~move)|np.roll(move,1,1)
        if t>=0:history[:,t]=cars
    return [dict(raw=(a.reshape(N,12,4).sum(-1)-2)/2,cells=np.packbits(a,axis=1),site=s)
            for a,s in zip(history,site)]


def records():
    items=[]
    for c in CASES:
        for s,a in zip(SEEDS,physical(SEEDS,c)):
            r=np.random.default_rng([s,390])
            perm=r.permutation(12)
            init=r.normal(0,.25,(3,4,2,2))
            schedule=np.concatenate([r.permutation(np.arange(32)%2+2 if 128<=j<256 else np.arange(32)%4)
                                     for j in range(N//32)]).astype('b')
            ref=np.random.default_rng([s,36]).integers(4,size=N).astype('b')+4
            end=np.random.default_rng([s,37]).integers(4,size=N).astype('b')+8*(schedule>=2).astype('b')
            order=np.concatenate([r.permutation(B)+j*B for j in range(4)]).astype('i')
            items.append(dict(a,seed=s,case=c,perm=perm,init=init,schedule=schedule,ref=ref,end=end,order=order))
    return items


def input_rows(items):
    return np.stack([a['raw'][idx][:,a['perm']] for a in items for idx in (slice(None),a['order'])])


def process(items,y):
    n=len(y)
    def repeated(key):return np.repeat(np.stack([a[key] for a in items]),2,axis=0)
    ref,end,schedule=map(repeated,('ref','end','schedule'))
    net=Sparse(repeated('init'))
    mem=History(n)
    idx=np.arange(n)
    pred=np.empty((n,N,2,len(METHODS),4),'f')
    code=np.empty((n,N,3,2),'f')
    snap=[]
    prev=np.zeros((n,4,2))
    def save():
        fields=[net.u,net.w,net.theta[:,2],net.history[:,2],net.ring[:,2],prev,
                mem.last,mem.total,mem.count,mem.ref,mem.wide,*mem.weights]
        snap.append(np.column_stack([v.reshape(n,-1) for v in fields]))
    for t in range(N):
        j=t%4
        if t%1024==0:save()
        if t==B:net.capture()
        if j==0:net.issue(t)
        x=mem.input()
        xx=x[:,END]
        h=sensitivity(net.w[:,END],xx)
        u=dot(net.u[:,END],xx)
        f=net.p[:,2,j]*net.g[:,2,None]
        blind=u+dot(h,f[:,None])
        late=u+dot(h,prev[:,j,None])
        prev[:,j]=f
        old=blind
        if net.old is not None:
            old=dot(net.old[0][:,END],xx)+dot(sensitivity(net.old[1][:,END],xx),f[:,None])
        direct=mem.predict(u,END)
        before=np.concatenate([np.stack([blind,late,old,u],1),direct],1)
        pred[:,t,:,:9]=before.reshape(n,9,2,4).swapaxes(1,2)
        b=ref[:,t]
        a=end[:,t]
        early=y[idx,t,b]
        s=net.observe_early(j,b,x[idx,b],early)
        code[:,t]=np.stack([f,s[:,5],s[:,2]],1)
        after=u[:,None]+s[:,[5,2]]@h.transpose(0,2,1)
        pred[:,t,:,9:]=after.reshape(n,2,2,4).swapaxes(1,2)
        outcome=y[idx,t,a]
        net.resolve(j,a,x[idx,a],outcome,(schedule[:,t]==1)|(schedule[:,t]==2))
        mem.observe(direct,a,outcome,b,early,y[:,t,4:8])
    save()
    return dict(pred=pred,code=code,state=np.stack(snap,1))


def run(items):
    output=process(items,input_rows(items))
    return [{k:v[2*i:2*i+2] for k,v in output.items()} for i in range(len(items))]


def load(seed,case):
    with np.load(BASE/'runs'/f'{seed}_{case}.npz') as z:return dict(z)


if __name__=='__main__':
    items=records()
    for a,r in zip(items,run(items)):
        np.savez_compressed(BASE/'runs'/f"{a['seed']}_{a['case']}.npz",**a,**r)
        print(a['seed'],a['case'],flush=True)
