"""Independent reconstruction from the exogenous draws and actual issued movements."""
from score import *
def eq(x,y,tol=1e-9):
    np.testing.assert_allclose(x,y,atol=tol,rtol=tol)
def check_fit(x,y,beta):
    d=x.shape[-1]
    xx=x.reshape(48,-1,d);yy=y.reshape(48,-1)
    g=xx.transpose(0,2,1)@xx
    cross=xx.transpose(0,2,1)@yy[...,None]
    for j in range(1,48):
        g[j]+=.8*g[j-1];cross[j]+=.8*cross[j-1]
    chol=np.linalg.cholesky(g[:-1]+np.eye(d))
    eq(beta[0],0)
    eq(beta[1:],np.linalg.solve(chol.transpose(0,2,1),np.linalg.solve(chol,cross[:-1]))[...,0])

def signals(s,n,d,b,which,angle):
    r=np.random.default_rng([s,n,d,74,1,b]);t=np.arange(64)
    def axes(num):
        v=r.normal(size=(64,num,2,6))
        # QR with diagonal sign adjustment rather than the simulator's Gram-Schmidt
        Q,R=np.linalg.qr(v.swapaxes(2,3))
        return (Q*np.sign(np.diagonal(R,axis1=2,axis2=3))[:,:,None]).swapaxes(2,3)
    mid=16<=b<32
    motor=axes(n);sensors=axes(n)
    test=axes(1)[:,0] if mid else sensors[t,which]
    other=axes(1)[:,0]
    u=r.standard_normal((64,n+1,18,6))
    noise=r.standard_normal(u.shape)*.12
    mm=np.concatenate([motor,motor[t,which,None]],axis=1)
    ss=np.concatenate([sensors,test[:,None]],axis=1)
    latent=u@mm.swapaxes(2,3)
    z=1.5*np.tanh(latent) if d else latent.copy()
    if mid:z[:,-1]=latent[:,-1] if d else 1.5*np.tanh(latent[:,-1])
    y=(z*[1.6,.55])@ss+noise
    v=u[:,-1]@other.swapaxes(1,2)
    broken=((v if d else 1.5*np.tanh(v))*[1.6,.55])@test+noise[:,-1] if mid else y[:,-1]
    c=np.cos(angle)[:,None];v=np.sin(angle)[:,None]
    m,h=z[:,-1].transpose(2,0,1)
    turn=np.stack([m*c+h*v,h*c-m*v],axis=-1)
    rot=(turn*[1.6,.55])@test+noise[:,-1]
    return u,y,broken,rot

def similarity(a,b):
    num=(a*b).sum((-2,-1))
    return num/np.sqrt((a*a).sum((-2,-1))*(b*b).sum((-2,-1)))
def trans(x):return x.swapaxes(-1,-2)
def descriptors(u,y):
    g=trans(u)@u;h=trans(y)@y
    i=np.linalg.inv(g+np.eye(6));j=np.linalg.inv(h+np.eye(6))
    p=trans(u)@y;f=i@p
    cross=trans(np.roll(u,-1,axis=-2))@y
    # y rolled forward means u at k+1 is paired with y at k.
    return [f@j@trans(p),f,f@trans(f),h,g,i@cross@j@trans(cross)]
def projector(f):
    eig=np.linalg.eigh(f@trans(f))[1][...,-2:]
    return eig@trans(eig)

def audit(s,n,d):
    a=draw(s,n,d);r=read(s,n,d)
    with np.load(BASE/'geometry'/path(s,n,d).name) as z:ex=dict(z)
    tab=json.loads((BASE/'summary.json').read_text())[DOM[d]+str(n)]
    aux=json.loads((BASE/'extra.json').read_text())[DOM[d]+str(n)]
    t=np.arange(N);batch=t//64;k=n//4
    requested=a['requested'];keep=r['keep'];winner=r['win']
    angles=np.random.default_rng([s,n,d,74,2]).uniform(-np.pi,np.pi,1024)
    ctx=np.vstack([np.zeros((2,2)),a['context']])
    h=np.column_stack([ctx[1:-1],ctx[:-2]])
    for j in range(2):check_fit(h,a['context'][:,j],r['cw'][:,j])
    f=np.einsum('tji,ti->tj',r['cw'][batch],h);eq(f,r['forecast'])
    feat=np.stack([np.ones((N,n))]+[a['tag'][:,:,i]*f[:,j,None] for i in range(2) for j in range(2)],axis=-1)
    cmds=a['commands']
    score=np.einsum('tci,ti->tc',cmds,a['y'])
    eq(np.linalg.norm(cmds,axis=2),1)
    for j in range(14):
        picked=r['choice'][:,j]
        eq(r['reward'][:,j],score[t,picked])
        act=cmds[t,picked]
        if j in (11,12):
            if j==11:check_fit(act,r['reward'][:,11],r['fw'])
            pred=(cmds@r['fw'][batch,:,None])[...,0] if j==11 else np.zeros_like(score)
        else:
            m=0 if j==13 else j
            w=winner[:,m]
            x=a['x'][t,w]*(w>=0)[:,None];design=feat[t,w]
            value=(act*x).sum(-1)
            if j!=13:
                check_fit(design*value[:,None],r['reward'][:,j],r['rw'][:,j])
                rw=r['rw'][batch,j]
            else:rw=r['rw'][16,0]*(t>=1024)[:,None]
            pred=np.einsum('tci,ti->tc',cmds,x)*(design*rw).sum(1)[:,None]
            if j<11 and j!=8:
                pr=(feat@r['pw'][batch,j,:,None])[...,0] if j!=6 else np.zeros((N,n))
                priority=np.where(a['ties']>=n-k//4,np.inf,pr)
                cut=np.partition(priority,n-k,axis=1)[:,n-k,None]
                high=priority>cut;rank=np.where(priority==cut,a['ties'],-1)
                lim=np.sort(rank,axis=1)[t,high.sum(1)-k]
                eq(keep[:,j],high|(rank>=lim[:,None]))
                a0,a1=np.nonzero(keep[:,j]);g=(a1==w[a0]).astype(float)
                if j!=7:g*=((2*r['reward'][:,j]-value)*value)[a0]
                check_fit(feat[a0,a1],g,r['pw'][:,j])
        eq(pred.argmax(1),picked);eq(pred.max(1),r['pred'][:,j])
    eq(keep[:,8],1)
    eq(winner[:1024,10],winner[:1024,0])
    for b in range(48):
        mid=16<=b<32;g=slice(b*64,(b+1)*64);u0=np.arange(64);e=slice((b-16)*64,(b-15)*64)
        u,y,bad,rot=signals(s,n,d,b,requested[g],angles[e] if mid else np.zeros(64))
        eq((u**2).sum((1,2,3)),r['effort'][g])
        z=descriptors(u,y);new=descriptors(u[:,-1],bad)[0]
        vals=np.stack([similarity(v[:,:-1],v[:,-1:]) for v in z]+[similarity(z[0][:,:-1],new[:,None])],1)
        eq(vals,r['sim'][g],6e-8)
        eligible=np.where(keep[g],vals[:,[0,1,2,3,4,5,0,0,0,0,6]],-np.inf)
        ids=np.where(eligible.max(2)>=.65,eligible.argmax(2),-1)
        ids[:,9]=np.where(keep[g,9][u0,requested[g]],requested[g],-1)
        eq(ids,winner[g])
        if not mid:continue
        ix=np.nonzero(keep[g,0])[1].reshape(64,k)
        turn=descriptors(u[:,-1],rot)
        for m,typ in enumerate([0,2,1]):
            stored=z[typ][u0[:,None],ix]
            if typ==1:stored=projector(stored)
            for hidx,q in enumerate([z[typ][:,-1],turn[typ]]):
                if typ==1:q=projector(q)
                cv=similarity(stored,q[:,None])
                w=np.where(cv.max(1)>=.65,ix[u0,cv.argmax(1)],-1)
                eq(w,ex['win'][e,m,hidx])
                xx=a['x'][g][u0,w]*(w>=0)[:,None]
                yhat=(cmds[g]@xx[...,None])[...,0]*(feat[g][u0,w]@r['rw'][b,0])[:,None]
                eq(yhat.max(1),ex['pred'][e,m,hidx]);eq(yhat.argmax(1),ex['choice'][e,m,hidx])
                eq(score[g][u0,yhat.argmax(1)],ex['reward'][e,m,hidx])
    windows0={'Life':t}
    for key,ii in zip(['Start','Change','Return'],np.split(t,3)):
        windows0[key]=ii;windows0[key+'Early']=ii[:128];windows0[key+'Late']=ii[-512:]
    ii=windows0['Change'];useful=a['signal'][ii]
    windows0.update(Useful=ii[useful],Independent=ii[~useful])
    delta=score.max(1)[:,None]-r['reward']
    for name,ii0 in windows0.items():
        rec=tab[name]['raw'];x=delta[ii0].mean(0);u=requested[ii0,None];w=winner[ii0]
        for key,v in dict(count=len(ii0),regret=x,saving=100-100*x/x[12],payoff=r['reward'][ii0].mean(0),
            mse=((r['pred'][ii0]-r['reward'][ii0])**2).mean(0),kept=keep[ii0,:,u[:,0]].mean(0)*100,
            hit=(w==u).mean(0)*100,false=((w>=0)&(w!=u)).mean(0)*100).items():eq(v,rec[key][s-87400])
    er=score[ii].max(1)[:,None,None]-ex['reward']
    eq(100-100*er.mean(0)/delta[ii,12].mean(),aux['raw'][s-87400][0])
    eq(100*(ex['win']==requested[ii,None,None])[useful].mean(0),aux['raw'][s-87400][1])
if __name__=='__main__':
    par=job(int(sys.argv[1]));audit(*par);print(*par,'verified',flush=True)
