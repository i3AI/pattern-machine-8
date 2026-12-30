"""Independent reconstruction from primitive draws and archived motor trajectories."""
from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=2e-9,rtol=2e-9)
class Fit:
    def __init__(self,p,d,k=2):
        self.g=np.zeros((k,p+1,p+1));self.h=np.zeros((k,p+1,d));self.w=self.h.copy()
    def learn(self,x,y):
        x=np.concatenate((np.ones_like(x[...,:1]),x),axis=-1)
        self.g=.9*self.g+x.swapaxes(1,2)@x
        self.h=.9*self.h+x.swapaxes(1,2)@y
        chol=np.linalg.cholesky(self.g+np.eye(x.shape[-1]))
        self.w=np.linalg.solve(chol.swapaxes(1,2),np.linalg.solve(chol,self.h))
from extra import get
def verify(s,d,c):
    r=load(s,d,c)
    b=get(s,d,c)
    a=draw(s,d)
    assert (s,d,c)==(r['seed'],r['d'],r['c'])
    for k in b:r[k]=np.concatenate((r[k],b[k]),axis=int(k!='reader'))
    mask=r['mask']
    check(mask,a['mask'][:N]);check(a['ticks'],r['ticks'])
    gap=~mask.all(1)
    assert mask[:G].all() and np.all(mask[gap].sum(1)==d//2)
    steps=np.flatnonzero(gap).reshape(-1,8)-np.arange(G,N,B)[:,None]
    assert np.all(np.diff(steps,axis=1)==1) and steps.min()>=8 and steps.max()<=30
    u=r['cmd'];count=u.shape[1]
    check(u[:G],np.repeat(a['random'][:G,None],count,axis=1))
    z=np.zeros((N+1,count,d))
    for t in range(N):
        ring=(c=='Ring') if t<S or t>=H else (c=='Drift')
        z[t+1]=u[t]+a['eps'][t]+(1.45*z[t]-.72*z[t-1] if ring else .9*z[t])
    m,q=a['maps'];check(m@m.T,np.eye(d));check(q@q.T,np.eye(d))
    check(q@m.T+m@q.T,np.zeros((d,d)))
    x=z@m;x[L:H]=z[L:H]@q;x+=a['nx'][:,None]
    y=z@a['p']+a['ny'][:,None]
    check(y[r['ticks']],r['y'])
    cost=np.mean((y[1:]-a['goal'][:,None])**2,2)+.05*np.mean(u**2,2)
    check(cost,r['loss'][:,:,0])
    test=a['test']@m;test[L:H]=a['test'][L:H]@q;test+=a['nt']
    target=a['test']@a['p']
    fast=Fit(d,d,count);dense=Fit(d,d,1);reader=Fit(d,d,count)
    time=Fit(3,1,6*d)
    selected=[0,1,2,3,9,10]
    history=np.zeros((6,d,3));prior=np.zeros((count,d))
    idx={tick:i for i,tick in enumerate(r['ticks'])}
    for t in range(0,N,B):
        j=slice(t,t+B)
        b=fast.w[:,1:].copy();b[7]=dense.w[0,1:];b[8]=0
        w=reader.w[:,1:]
        code=np.empty_like(x[j])
        inputs=np.empty((B,6,d,3));values=np.empty((B,6,d))
        for h in range(B):
            i=t+h
            visible=x[i]*mask[i];visible[7]=x[i,7];visible[8]=0
            obs=np.einsum('mi,mji->mj',visible,b)
            weights=time.w.reshape(6,d,4)
            f=np.clip(weights[:,:,0]+(history*weights[:,:,1:]).sum(2),-4,4)
            inputs[h]=history
            forecast=np.zeros_like(obs);forecast[selected]=f
            forecast[3]=0
            forecast[[2,10]]=np.roll(forecast[[2,10]],1,axis=1)
            forecast[4]=np.clip(prior[4],-4,4)
            forecast[5]=np.clip(prior[5]+(u[i-1,5] if i else 0),-4,4)
            sensor=np.where(mask[i],x[i,3],f[3])
            value=obs.copy()
            if gap[i]:
                for l in (0,2,4,5):
                    cols=b[l][:,mask[i]]
                    value[l]=forecast[l]+cols@(x[i,l,mask[i]]-forecast[l]@cols)
                value[[1,10]]=(forecast[[1,10]]+obs[[1,10]])/2
                value[3]=b[3]@sensor
                value[9]=.5*obs[9]
                value[:7]=value[:7].clip(-4,4)
                value[9:]=value[9:].clip(-4,4)
            values[h]=value[selected];values[h,3]=sensor
            action=u[i,selected].copy();action[3]=u[i,3]@b[3]
            history=np.stack((values[h],history[:,:,0],action),axis=-1)
            prior=code[h]=value
            if i in idx:
                k=idx[i]
                for key,arr in [('x',visible),('effect',b),('prior',forecast),('code',value),('local',f[3])]:
                    check(arr,r[key][k])
        read=lambda a:reader.w[:,0]+np.einsum('tmj,mji->tmi',a,w)
        p=read(code)
        common=read(np.einsum('ti,mji->tmj',test[j],b))
        check(np.mean((common-target[j,None])**2,2),r['loss'][j,:,2])
        check(np.mean((p-y[j])**2,2),r['loss'][j,:,1])
        for i in range(t,t+B):
            if i in idx:check(p[i-t],r['pred'][idx[i]])
        if t>=G:
            err=np.einsum('tmi,mji->tmj',a['goal'][j,None]-p,w)
            check(.45*err.clip(-1,1),u[j])
        else:
            labels=y[j].copy();labels[:,8]=0
            reader.learn(code.swapaxes(0,1),labels.swapaxes(0,1))
        diff=x[t+1:t+B+1]-x[j]
        v=~gap[j];pairs=v & np.r_[v[1:],True]
        fast.learn(u[j][pairs].swapaxes(0,1),diff[pairs].swapaxes(0,1))
        dense.learn(u[j,7][None],diff[:,7][None])
        valid=np.flatnonzero(np.convolve(v.astype(int),np.ones(3),'valid')==3)+2
        time.learn(inputs[valid].transpose(1,2,0,3).reshape(6*d,-1,3),
                   values[valid].transpose(1,2,0).reshape(6*d,-1,1))
    check(r['reader'],reader.w)
if __name__=='__main__':
    d,c=JOBS[int(sys.argv[1])]
    for s in SEEDS:verify(s,d,c)
    print(d,c,'11 methods verified',flush=True)
