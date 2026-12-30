"""Replay without the learner's fitting, contact selection or scoring functions."""
from score import *

def eq(u,v,tol=2e-8):
    np.testing.assert_allclose(u,v,atol=tol,rtol=tol)

def triple(a):
    n=a.shape[-1]
    return a[..., (np.arange(n)[:,None]+[-1,0,1])%n]

def inspect(r,n):
    x=r['x']
    assert x.shape==(T+1,2,n)
    eq(np.sort(r['perm'],axis=-1),np.broadcast_to(np.arange(4),(2,n,4)))
    eq(np.sort(2*r['group']+r['lag']//16,axis=1),np.tile(np.arange(n//2).repeat(2),(2,1)))
    g=np.tile(r['group'],(T,1,1))
    g[4096:8192,1]=(g[4096:8192,1]+1)%(n//4)
    b=np.take_along_axis(r['drive'][16:,None,:],g,axis=2)
    follow=np.take_along_axis(r['drive'][:-16,None,:],g,axis=2)
    b=np.where(r['lag']==0,b,follow)
    private=np.zeros_like(b,dtype=bool)
    for j in range(32):private[j:]|=r['onset'][:T-j]
    law=np.take_along_axis(r['perm'][None],((b+private)%4)[...,None],axis=-1)[...,0]
    pred=np.where(law%2,np.roll(x[:-1],-1,2),np.roll(x[:-1],1,2))
    pred[law>=2]*=-1
    eq(x[0],r['init'])
    eq(x[1:,0],.18*x[:-1,0]+.72*pred[:,0]+r['noise'][:,0])
    u=r['noise'][:,1]
    eq(x[1:,1],np.where(u<.7,pred[:,1],np.where(u<.86,x[:-1,1],np.where(u<.93,-1,1))))
    return g,b,private,law

def calc(r,n):
    x=r['x']
    features=triple(x[:-1]).reshape(T,2*n,3)
    target=x[1:].reshape(T,2*n)
    z=np.concatenate([features,target[...,None]],-1)
    # Check all unit ridge normal equations in independently accumulated moments.
    sums=np.zeros((T+1,2*n,4,4))
    np.cumsum(z[...,None]*z[...,None,:],axis=0,out=sums[1:])
    for name,width,ends in [('bank',64,np.arange(64,T+1,64)),('recent',64,np.arange(0,T,8)),('fast',12,np.arange(0,T,8))]:
        a=sums[ends]-sums[np.maximum(0,ends-width)];w=r[name]
        eq(w+np.einsum('tnij,tnj->tni',a[...,:3,:3],w),a[...,:3,3])
    del sums,z
    t=np.arange(T//8)
    valid=(8*t-8)//64
    ix=np.maximum(0,valid[:,None]-24)+np.arange(24)
    legal=ix<valid[:,None]
    f=features.reshape(-1,8,2*n,3)
    y=target.reshape(-1,8,2*n)
    def residuals(shift):
        loss=np.zeros((len(t),2*n,24))
        for k in range(24):
            m=legal[:,k];j=t[m]+shift
            forecasts=np.einsum('rtni,rni->rtn',f[j],r['bank'][ix[m,k]])
            loss[m,:,k]=np.mean((y[j]-forecasts)**2,1)
        avg=loss.sum(-1)/np.maximum(1,legal.sum(1,keepdims=True))
        q=(avg[:,:,None]-loss)*legal[:,None]
        return q,avg
    q,e=residuals(-1);p,d=residuals(0)
    return ix,legal,q,p,e,d

def unit(q):return q/np.where((v:=np.sqrt((q*q).sum(-1,keepdims=True)))<1e-10,1,v)

def links(r,n,h,y,e,d):
    x=r['x'].reshape(-1,2*n)
    cur=r['contacts']
    trials=r['trials']
    assert np.all(np.diff(np.sort(trials,axis=-1),axis=2)>0)
    assert np.all(trials[:,:n]>=n) and np.all(trials[:,n:]<n)
    eq(cur[0],np.broadcast_to(trials[0,:,0],cur[0].shape))
    for j in range(len(cur)-1):
        s=slice(16*j,16*(j+1))
        raw=x[max(j*128-8,0):j*128+120]
        dest=x[max(j*128,8):(j+1)*128]
        for i in range(3):
            idx=np.column_stack([cur[j,i],trials[j]])
            if not i:
                v=(h[s][:,idx]*y[s][:,:,None,:]).sum(-1).mean(0)
            if i==1:
                v=abs((raw[:,idx]*dest[:,:,None]).sum(0))/128
            if i==2:
                a=e[s][:,idx];b=d[s]
                a-=a.mean(0);b=b-b.mean(0)
                v=(unit(a.transpose(1,2,0))*unit(b.T)[:,None]).sum(-1)
            hit=idx==cur[j+1,i,:,None]
            assert hit.any(1).all()
            eq(np.where(hit,v,-np.inf).max(1),v.max(1))

def issues(r,n,g,ix,legal,q,p,e,d):
    h=unit(q);y=unit(p)
    links(r,n,h,y,e,d)
    roles=r['contacts'].repeat(16,axis=0)
    t=np.arange(len(h))[:,None]
    sender=h[t,roles[:,0]]
    told=np.empty_like(roles[:,0])
    for j in (0,512,1024):
        groups=g[j*8].ravel()
        for i,tag in enumerate(groups):
            a=np.flatnonzero((groups==tag)&(r['lag'].ravel()==0)&((np.arange(2*n)<n)!=(i<n)))
            told[j:j+512,i]=a[0]
    for k in range(9):
        if k==5:v=h+sender
        elif k==6:v=sender
        elif k==8:v=h
        else:
            a=q if k==4 else h
            if k==3:
                b=sender.copy()
                for j,m in enumerate(legal.sum(1)):
                    if m:b[j,:,:m]=np.roll(b[j,:,:m],m//2,axis=-1)
            elif k==4:b=q[t,roles[:,0]]
            else:b=h[t,told if k==7 else roles[:,k]]
            goal=p if k==4 else y
            acc=np.zeros((len(a),2*n,2,3))
            for u,f in enumerate([a,b]):
                for z,l in enumerate([a,b,goal]):
                    acc[:,:,u,z]=(f*l).sum(-1)
            for j in range(1,len(a)):acc[j]+=.98*acc[j-1]
            w=r['slow'][5 if k==7 else k]
            eq(w[0],0)
            eq(w[1:]+np.einsum('tnij,tnj->tni',acc[:-1,:,:,:2],w[1:]),acc[:-1,:,:,2])
            v=w[...,0,None]*a+w[...,1,None]*b
            v[(w==0).all(-1)]=a[(w==0).all(-1)]
        chosen=r['chosen'][k]
        assert np.all((chosen<0)==np.broadcast_to(~legal[:,1:2],chosen.shape))
        rows,loc=np.nonzero(chosen>=0)
        pos=chosen[rows,loc]-ix[rows,0]
        assert (pos>=0).all() and legal[rows,pos].all()
        eq(v[rows,loc,pos],np.where(legal[:,None,:],v,-np.inf).max(-1)[rows,loc])
    return h

def check(s,n):
    r=read(s,n);g,b,private,law=inspect(r,n)
    info=calc(r,n)
    h=issues(r,n,g,*info)
    del info
    issued=normal(evidence(r["x"])[1][2])
    eq(issued,h)
    p=play(r)
    assert np.array_equal(digest(p),r['digest'])
    x=r['x']
    origins=np.arange(T-1)
    mask={k:np.broadcast_to(((origins>=lo)&(origins<hi))[:,None,None],law[:-1].shape)
        for k,lo,hi in [('Life',0,T),('A',0,T//3),('B',T//3,2*T//3),('Return',2*T//3,T),
                        ('EarlyB',4096,4608),('EarlyReturn',8192,8704),('LateB',6144,8192),('LateReturn',10240,T)]}
    mask['Dissent']=private[:-1];mask['Quiet']=~private[:-1]
    arrival=(b!=np.roll(b,1,axis=0))&~private&~np.roll(private,1,axis=0)&(r['lag']>0)
    arrival[::4096]=False
    early=arrival.copy()
    for j in range(1,8):early[j:]|=arrival[:-j]
    mask.update(Arrival=arrival[:-1],Early=(early&~private)[:-1])
    rec=json.loads(file(s,n).read_text())
    timing=json.loads((BASE/'timing'/file(s,n).name).read_text())
    for d in range(2):
        y=np.stack([x[1:-1,d],x[2:,d]])
        places=np.arange(n)+d*n
        block=origins//8
        f=triple(x[:-2,d])
        z=rec[key(n,d)]
        for k in range(len(METHODS)):
            if k<9:
                pick=r['chosen'][k,:,places].T
                u=np.where(pick[...,None]<0,r['recent'][:,places],r['bank'][pick,places])[block]
            elif k<11:u=r['recent' if k==9 else 'fast'][block][:,places]
            else:
                l=law[:-1,d]
                u=np.zeros_like(f)
                u[:,:,1]=[.18,.16][d]
                u[:,:,0]=(l%2==0)*np.where(l>=2,-1,1)*[.72,.70][d]
                u[:,:,2]=(l%2==1)*np.where(l>=2,-1,1)*[.72,.70][d]
            first=np.einsum('tri,tri->tr',f,u)
            eq(first,p[0,k,:,d]);eq(np.einsum('tri,tri->tr',triple(first),u),p[1,k,:,d])
        loss=(p[:,:,:,d]-y[:,None])**2
        other=r['contacts'][origins//128][:,:,places]%n
        assert (other<n).all()
        matched=(g[origins[:,None,None],1-d,other]==g[:-1,d,None])
        leads=r['lag'][1-d,other]==0
        for tag,m in mask.items():
            m=m[:,d]
            row=z['rows'][tag]
            assert row['count']==m.sum()>0
            eq(row['loss'],np.einsum('hmti,ti->hm',loss,m)/m.sum())
            eq(row['contact'],[(v*m[:,None]).sum((0,2))/m.sum() for v in (matched,leads,matched&leads)])
        for e in z['examples']:
            t,i=e['t'],e['i']
            l=places[i];a=t//8;peer=r['contacts'][t//128,0,l]
            eq(e['peer'],other[t,:,i])
            eq(e['weights'],r['slow'][0,a,l])
            eq(e['input'],x[t,d,np.arange(i-2,i+3)%n])
            eq(e['truth'],y[:,t,i]);eq(e['pred'],p[:,:,t,d,i])
            eq(e['incoming'],triple(p[0,:,t,d])[:,i])
            eq(e['chosen'],r['chosen'][:,a,l])
            eq(e['reports'][:2],[h[a,l],h[a,peer]])
            eq(e['reports'][2],np.array(e['weights'])@np.array(e['reports'][:2]))
            assert e['start']==(a-1)//8-24
        # Delayed substitution evaluated independently on histories that share the same bank.
        u,j=np.nonzero(mask['Arrival'][:,d])
        q=u//8
        ends=(q*8-8)//64
        ok=(ends>=2)&(q*8-24>=ends*64)
        u,j,q,ends=[v[ok] for v in (u,j,q,ends)]
        target=timing[key(n,d)]
        tag=matched[u,0,j];lead=leads[u,0,j]
        loc=places[j];peer=other[u,0,j]+(1-d)*n
        reports=np.stack([h[q,loc],h[q-2,peer]],1)
        score=np.einsum('nf,nfk->nk',r['slow'][0,q,loc],reports)
        start=np.maximum(0,ends-24)
        score[np.arange(24)[None,:]+start[:,None]>=ends[:,None]]=-np.inf
        # Direct residuals and expanded moments can break a tie differently.
        # Reproduce exact machine choices, then require an independent maximum.
        coef=r['slow'][0,q,loc]
        direct=coef[:,:1]*issued[q,loc]+coef[:,1:]*issued[q-2,peer]
        direct=np.where((coef==0).all(1,keepdims=True),issued[q,loc],direct)
        direct[np.arange(24)[None,:]+start[:,None]>=ends[:,None]]=-np.inf
        pick=direct.argmax(1)
        gap=score.max(1)-score[np.arange(len(q)),pick]
        eq(gap,0,1e-12)
        mixed=pick!=score.argmax(1)
        if mixed.any():print("tie",s,n,d,sum(mixed),float(gap.max()),flush=True)
        choice=start+pick
        past=(r['bank'][choice,loc]*f[u,j]).sum(-1)
        costs=np.stack([loss[0,0,u,j],(past-y[0,u,j])**2,loss[0,8,u,j],loss[0,9,u,j]])
        for label,group in [('Leader',tag&lead),('Follower',tag&~lead),('Other',~tag)]:
            assert target[label]['count']==sum(group)
            if group.any():eq(costs[:,group].mean(1),target[label]['loss'])
    print(s,n,flush=True)
if __name__=='__main__':check(*job(int(sys.argv[1])))
