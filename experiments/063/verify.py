"""Separate recurrence, signed cue check, fixed-weight derivatives and ridge replay."""
from run import *
from pm8.hold import trace
import sys
def check(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-10,atol=2e-10)

def derivatives():
    r=np.random.default_rng(63)
    w=r.normal(size=(2,5))
    data=[(r.normal(size=(5,5)),r.normal(size=(5,2)),r.normal(size=5)) for _ in range(9)]
    def evaluate(w):
        f=np.zeros(2);h=f.copy()
        e=np.zeros((2,5));j=e.copy();q=e.copy()
        for xx,vs,z in data:
            for x,v in zip(xx,vs):
                g=gate(w[0],x)
                e=trace(e,f,v,g,x)
                f=write(f,v,g)
            a=gate(w[1],z)
            j=j+a*(e-j)
            q=trace(q,h,f,a,z)
            h=write(h,f,a)
        return h,np.stack([j,q])
    exact=evaluate(w)[1]
    for i in range(10):
        dw=np.eye(10)[i].reshape(2,5)*1e-5
        check(exact[i//5,:,i%5],(evaluate(w+dw)[0]-evaluate(w-dw)[0])/2e-5)

def raw_check(a,records):
    for k in range(2):
        gram=np.zeros((5,5));rhs=np.zeros(5)
        x=[]
        for j,r in enumerate(records):
            h=np.vstack((np.zeros((3,2)),r['v']))
            z=np.stack([h[r['end']+i,:j+1] for i in range(4)],-1)
            x.append(np.concatenate([np.ones_like(z[:,:,:1]),z],2))
        for t in range(0,D,32):
            u=slice(t,t+32)
            L=np.linalg.cholesky(gram+np.eye(5))
            b=np.linalg.solve(L.T,np.linalg.solve(L,rhs))
            for j in range(2):
                check(x[j][u]@b,a['pred'][j,j^k,u,8,:j+1])
            z=x[k][u].reshape(-1,5)
            gram=.9*gram+z.T@z
            rhs=.9*rhs+z.T@records[k]['y'][u,:1+k].ravel()

def verify(seeds):
    rows=[load(s) for s in seeds]
    records=[]
    for s,a in zip(seeds,rows):
        assert s==a['seed']
        r=[generate(s,i) for i in range(2)]
        raw_check(a,r)
        records.extend(r)
        for k,v in enumerate(r):
            assert np.all(v['count'][:S]<=5) and np.all(v['count'][S:2*S]>=4)
            f=np.zeros(2);h=f.copy();age=0
            prior=-1
            for t,now in enumerate(v['end']):
                ix=v['zf'][prior+1:now+1].nonzero()[0]
                if len(ix):f=v['v'][prior+1+ix[-1]]
                age+=1
                if v['zs'][t]:h=f;age=0
                assert age==a['age'][k,t]
                assert (a['pred'][k,:,t,11]==h).all()
                prior=now
            for key in ['count','zs','age','y']:np.testing.assert_array_equal(a[key][k],v[key])
            np.testing.assert_array_equal(a['last'][k],v['zf'][v['end']])
            check(a['pred'][k,0,1:,9],v['y'][:-1])
            check(a['pred'][k,1,:,9],0)
            check(a['pred'][k,:,:,10],0)
    n=len(records)
    def stack(k):return np.concatenate([a[k] for a in rows])
    p=stack('pred')
    gate_log=stack('gate')
    w=stack('w')
    check(w[:,0,:,:,0],-1)
    check(w[:,0,:,:,1:],0)
    d=(np.arange(n)%2+1)[:,None,None]
    offsets=np.cumsum([0]+[len(r['v']) for r in records[:-1]])
    fast=np.concatenate([r['xf'] for r in records])
    inputs=np.concatenate([r['v'] for r in records])
    slow=np.stack([r['xs'] for r in records])
    count=stack('count')
    y=stack('y')
    H=np.zeros((2,n,2,6,2))
    E=np.zeros((2,n,4,2,5))
    J=np.zeros_like(E[0,:,1])
    ix=offsets.copy()
    pair=np.column_stack((np.arange(n),np.arange(n)^1))
    def advance(k,obs,x):
        coeff=w[pair,t,k][:,:,[0,1,2,3,0,0]]
        coeff[:,:,5,1:]*=-1
        g=.5+.5*np.tanh(.5*np.einsum('nbij,nj->nbi',coeff,x))
        g[:,:,4]=.25
        if not k:g[count[:,t]<=j]=0
        old=H[k]
        a=g[:,0,:4,None,None]
        slope=(obs-old)[:,0,:4,:,None]*x[:,None,None,:]
        E[k]=(1-a)*E[k]+a*(1-a)*slope
        if k:E[k,:,2]=(a*(1-a)*slope)[:,2]
        else:
            mask=count[:,t]>j
            E[k,mask,2]=(a*(1-a)*slope)[mask,2]
        H[k]=(1-g[...,None])*old+g[...,None]*obs
        return g
    fit=np.zeros_like(w)
    returned=np.zeros_like(p[:,:,:,:8])
    gs=np.empty_like(gate_log)
    for t in range(D):
        if t==S:
            old=H[1,:,:,0].copy()
            fixed=w[pair,t,1,0]
        for j in range(max(count[:,t])):
            indices=np.minimum(ix,len(inputs)-1)
            gf=advance(0,inputs[indices,None,None],fast[indices])
            mask=count[:,t]==j+1
            gs[mask,:,t,0]=gf[mask]
            ix+=count[:,t]>j
        g=advance(1,H[0],slow[:,t])
        gs[:,:,t,1]=g
        returned[:,:,t,:6]=H[1]
        returned[:,:,t,6]=H[0,:,:,0]
        if t>=S:
            q=.5+.5*np.tanh(.5*np.einsum('nij,nj->ni',fixed,slow[:,t]))
            old=(1-q[...,None])*old+q[...,None]*H[0,:,:,0]
        returned[:,:,t,7]=old if t>=S else H[1,:,:,0]
        residual=y[:,t,None]-H[1,:,0,:4]
        A=E[0]*g[:,0,:4,None,None]
        J=(1-g[:,0,1,None,None])*J+A[:,1]
        A[:,1]=J
        for k,e in enumerate([A,E[1]]):
            change=np.einsum('nad,nadp->nap',residual,e)
            fit[:,t,k]=np.clip(w[:,t,k]+.15/d*change,-10,10)
            fit[:,t,k,3,1:]=0
    check(ix-offsets,count.sum(1))
    check(fit[:,:-1],w[:,1:])
    check(returned,p[:,:,:,:8])
    check(gs,gate_log)
    print(seeds[0],len(seeds),'verified',count.sum(),'fast inputs')
if __name__=='__main__':
    derivatives()
    b=int(sys.argv[1])
    verify(SEEDS[b*8:b*8+8])
