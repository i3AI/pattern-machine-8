"""Independent normal equations using recorded measurements, not the learner's updates."""
from score import *
def eq(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-6,atol=2e-6)
class Bank:
    def __init__(self,n,m,d):
        self.A=np.zeros((n,m,d,d));self.b=np.zeros((n,m,d,1))
    def fit(self):
        q=np.linalg.cholesky(self.A+np.eye(self.A.shape[-1]))
        return np.linalg.solve(q.swapaxes(-2,-1),np.linalg.solve(q,self.b))[...,0]
    def update(self,x,y,i):
        self.A*=.97;self.b*=.97
        r=np.arange(len(i))[:,None]
        np.add.at(self.b[...,0],(r,i),x*y[...,None])
        if x.shape[2]<10:
            np.add.at(self.A,(r,i),x[...,None]*x[:,:,None,:])
        else:
            for t in range(64):
                v=x[:,t];self.A[r[:,0],i[:,t]]+=v[:,:,None]*v[:,None,:]
def check(i):
    l,d,solo=job(i);y,s=stream(l,d,solo);r=read(i)
    n,L,m=r['choice'].shape;count=n*m
    assert L==l*(2 if solo else 4) and n==12
    idx=np.arange(n)[:,None];a=s[:,:,0];o=s[:,:,2:8]
    ref=y[idx,np.arange(L),a]
    context=np.ones((n,L+256,4));context[:,:,:1]=1;context[:,:256,1:]=0
    for t in range(L):
        u=ref[:,t]
        context[:,256+t,1:]=context[:,255+t,1:]*.96875+np.column_stack([u,u**2,u*(ref[:,t-1] if t else 0)])/32
    G=Bank(count,8,33);C=Bank(count,64,4);V=Bank(count,8,4)
    F=Bank(2*n,8,41);banks=[Bank(n,8,41) for _ in range(2)]
    tagged=np.zeros((n,L,8))
    groups=np.arange(count)//m;rows=np.arange(count)[:,None];eye=np.eye(8)
    sparse=eye[a]*ref[:,:,None]
    history=np.zeros((count,3,8))
    last=np.zeros((count,1,8))
    for t in range(0,L,64):
        w=slice(t,t+64);ts=np.arange(t,t+64)
        f=r['forecast'][:,w,:m].transpose(0,2,1,3).reshape(count,64,8).astype(float)
        j=r['choice'][:,w].transpose(0,2,1).reshape(count,64)
        q=y[groups[:,None],ts,j]
        current=sparse[groups,w];second=eye[j]*q[:,:,None]
        vv=np.concatenate([history,current+second],1)
        history=vv[:,-3:]
        x=np.concatenate([np.ones((count,64,1)),vv[:,2:66],vv[:,1:65],vv[:,:64],current],axis=2)
        e=q-np.take_along_axis(np.concatenate([last,f[:,:-1]],1),j[...,None],2)[...,0]
        last=f[:,63:]
        z=context[groups,t+256:t+320].copy()
        if not solo:
            z[3::m,:,1:]=0;z[4::m]=context[:,w]
        p=(x@G.fit().transpose(0,2,1)).clip(-1,1)
        gain=(z@C.fit().transpose(0,2,1)).reshape(count,64,8,8)
        var=(z@V.fit().transpose(0,2,1)).clip(0,4)
        score=var*np.mean(gain**2,axis=3)
        if not solo:
            score[2::m]=var[2::m]
            eq(gain[::m],r['gain'][:,w]);eq(p[::m],r['forecast'][:,w,7])
            eq(score.reshape(n,m,64,8).transpose(0,2,1,3),r['bid'][:,w])
            order=np.r_[np.arange(0,count,m),np.arange(1,count,m)]
            raw=np.concatenate([x[order],second[order]],2)
            full=(raw@F.fit().transpose(0,2,1)).clip(-1,1)
            eq(full[:n],r['forecast'][:,w,6]);eq(full[n:],r['forecast'][:,w,5])
            bank=banks[(t//l)%2]
            tagged[:,w]=(raw[:n]@bank.fit().transpose(0,2,1)).clip(-1,1)
        available=np.take_along_axis(score,o[groups,w],2)
        selected=np.take_along_axis(score,j[...,None],2)[...,0]
        forced=(s[groups,w,8]>0)|(rows%m==1)
        eq(available[:,:,0][forced],selected[forced])
        eq(available.max(2)[~forced],selected[~forced])
        eq((p+gain[rows,np.arange(64),j]*e[:,:,None]).clip(-1,1),f)
        if t+64<L:
            target=a[groups,t+1:t+65];label=ref[groups,t+1:t+65]
            G.update(x,label,target);V.update(z,e**2,j)
            C.update(z*e[:,:,None],label-p[rows,np.arange(64),target],j*8+target)
            if not solo:
                F.update(raw,label[order],target[order])
                bank.update(raw[:n],label[::m],target[::m])
    if not solo:np.save(BASE/f'tagged{i}.npy',tagged.astype('f'))
    print('independent fits',i,flush=True)
if __name__=='__main__':check(int(sys.argv[1]))
