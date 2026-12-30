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

def norm(a):
    l=np.sqrt((a*a).sum(-1))
    return a/np.where(l<1e-10,1,l)[...,None]

def center(a,valid):
    x=np.where(valid,a,0)
    return norm(np.where(valid,x-x.sum(-1,keepdims=True)/np.maximum(1,valid.sum(-1,keepdims=True)),0))

def bank_check(r,a):
    x=r['x']
    n=len(r['phase']);p=np.arange(n)
    t=np.arange(T//8)[:,None]*8+r['phase']
    valid=a['ids']>=0
    assert (r['length']>=40).all() and (r['length']<=88).all()
    assert (r['phase']>=0).all() and (r['phase']<8).all()
    repl=np.zeros((T+8,n),bool)
    for l in p:
        d=np.cumsum(r['length'][:,l])
        last=0;slots=[]
        for k,j in enumerate(np.searchsorted(t[:,l],d+8)):
            if j>=len(t):break
            goal=sorted(slots)+[-1]*(24-len(slots))
            assert (a['ids'][last:j,l]==goal).all()
            last=j
            if k<24:slots.append(k)
            else:
                slots[r['evict'][k,l]]=k
                repl[t[j,l]:t[j,l]+8,l]=True
        assert (a['ids'][last:,l]==sorted(slots)).all()
    f=triple(x).reshape(-1,n,3)
    y=x[1:].reshape(T,n)
    v=np.concatenate([f[:-1],y[...,None]],axis=-1)
    sums=np.zeros((T+1,n,4,4))
    np.cumsum(v[:,:,:,None]*v[:,:,None,:],axis=0,out=sums[1:])
    ends=np.cumsum(r['length'],axis=0)
    for w,i,j in [(a['recent'],t-64,t),(a['fast'],t-12,t),(a['bank'],ends-r['length'],ends)]:
        u=sums[j.clip(0,T),p]-sums[i.clip(0,T),p]
        eq(np.einsum('tnij,tnj->tni',u[...,:3,:3],w)+w,u[...,:3,3])
    u=sums[t,p]-sums[(t-8).clip(0),p]
    eq(a['code'][1],norm(np.linalg.solve(u[...,:3,:3]+np.eye(3),u[...,:3,3:])[...,0]))
    del sums
    eq(a['code'][2],norm(f[t,p]))
    valid_id=np.maximum(0,a['ids'])
    middles=(ends*2-r['length'])[valid_id,p[:,None]]
    eq(middles[valid],a['mid'][valid])
    w=a['bank'][valid_id,p[:,None]]*valid[:,:,:,None]
    eq(a['w'],w)
    for offset,tag,code in [(-8,'h',a['code'][0]),(0,'y',a['goal'])]:
        # Direct residuals on original samples, reversed memory ordering.
        data=np.empty_like(a[tag])
        for j in range(0,len(t),48):
            s=slice(j,j+48)
            ip=t[s,:,None]+offset+np.arange(8)
            fields=f[ip.clip(0,T),p[:,None]]
            forecast=fields@w[s,:,::-1,:].swapaxes(-1,-2)
            residual=forecast-y[ip.clip(0,T-1),p[:,None],None]
            data[s]=-(residual**2).mean(2)[:,:,::-1]
        z=center(data,valid)
        if offset==0:z[t+8>T]=0
        eq(a[tag],z)
        eq(norm(np.einsum('tnkf,tnk->tnf',w[:,:,::-1],z[:,:,::-1])),code)
    return repl[:T-1],t

def link_check(r,a,q,contacts,clock,told_ids):
    # Compute all trial regressions from the sum of the completed samples,
    # using a separate matrix inverse implementation for candidate scoring.
    n=len(r['phase']);p=np.arange(n)
    phase=r['phase']
    assert (np.diff(np.sort(r['trials'],axis=-1),axis=-1)>0).all()
    assert (r['trials'][:,:n//2]>=n//2).all() and (r['trials'][:,n//2:]<n//2).all()
    eq(contacts[0],np.tile(r['trials'][0,:,0],(4,1)))
    age=np.empty_like(a['h'])
    history=np.zeros((4,n,3,6))
    for j in range(T//128):
        s=slice(j*16,(j+1)*16)
        k=clock[s]
        if j in (32,64):history[3]=0
        ids=np.concatenate([contacts[j,:3,:,None],np.broadcast_to(r['trials'][j],(3,n,4))],axis=2)
        peer=np.concatenate([ids.reshape(-1),told_ids[16*j]])
        local=np.r_[np.tile(np.repeat(p,5),3),p]
        kind=np.r_[np.repeat(np.arange(3),n*5),np.zeros(n,dtype=int)]
        tick=(k[:,local]-phase[peer])//8
        msg=a['code'][kind,tick.clip(0),peer]*(tick>=0)[:,:,None]
        target=a['goal'][s][:,local]
        errors=np.zeros(len(local))
        focus=np.r_[np.arange(0,15*n,5),np.arange(15*n,16*n)]
        mom=np.zeros((len(local),3,6));mom[focus]=history.reshape(-1,3,6)
        for step in range(16):
            row=msg[step]
            solved=np.linalg.inv(mom[:,:,:3]+np.eye(3))
            pred=((row[:,None]@solved)@mom[:,:,3:])[:,0]
            eq(pred[focus].reshape(4,n,3),q[:,16*j+step])
            errors+=((pred-target[step])**2).sum(1)
            mom=.98*mom+row[:,:,None]*np.concatenate([row,target[step]],1)[:,None,:]
        if j+1<len(contacts):
            for b in range(3):
                loss=errors[b*5*n:(b+1)*5*n].reshape(n,5)
                valid=ids[b]==contacts[j+1,b,:,None]
                hit=np.where(valid,loss,np.inf).argmin(1)
                eq(loss[p,hit],loss.min(1))
                history[b]=mom[b*5*n+p*5+hit]
            history[3]=mom[-n:]
        # Age control. Compare every visible pair of private dates.
        ids=np.column_stack([contacts[j,3],r['trials'][j]])
        tick=(k[:,:,None]-phase[ids])//8
        idx=tick.clip(0)
        valid=a['ids'][idx,ids]>=0
        dist=abs(a['mid'][s][:,:,None,:,None]-a['mid'][idx,ids][:,:,:,None,:])
        match=np.where(valid[:,:,:,None,:],dist,99999).argmin(-1)
        raw=np.take_along_axis(a['h'][idx,ids],match,axis=-1)
        v=center(raw,a['ids'][s][:,:,None,:]>=0)
        age[s]=v[:,:,0]
        gain=(v*a['y'][s][:,:,None,:]).sum((0,3))
        if j+1<len(contacts):
            hit=ids==contacts[j+1,3,:,None]
            eq(np.where(hit,gain,-np.inf).max(1),gain.max(1))
    return age

def score_check(r,a,age,q,slow,clock):
    h=a['h'];valid=a['ids']>=0
    peer=r['contacts'][:,0].repeat(16,axis=0)
    j=((clock-r['phase'][peer])//8).clip(0)
    for i in range(9):
        if i==8:z=h
        else:
            if i==3:v=age
            elif i==4:v=center(h[j,peer],valid)
            else:
                if i<3:u=q[i]
                elif i==5:u=q[0][:,:,[2,0,1]]
                elif i==6:u=q[3]
                else:u=a['code'][0,j,peer]*(clock>=r['phase'][peer])[:,:,None]
                v=center((a['w']*u[:,:,None,:]).sum(-1),valid)
            w=slow[i]
            mat=np.stack([h,v,a['y']],-1)
            g=mat.swapaxes(-1,-2)@mat
            for m in range(1,len(g)):g[m]+=.98*g[m-1]
            eq(w[0],0)
            eq((g[:-1,:,:2,:2]@w[1:,...,None])[...,0]+w[1:],g[:-1,:,:2,2])
            z=(mat[...,:2]*w[:,:,None,:]).sum(-1)
            z[(w==0).all(2)]=h[(w==0).all(2)]
        pick=r['chosen'][i]
        assert ((pick>=0)==valid[:,:,1]).all()
        selected=(a['ids']==pick[:,:,None])&valid
        good=pick>=0
        eq(np.where(valid,z,-np.inf).max(-1)[good],np.where(selected,z,-np.inf).max(-1)[good])

def precheck(s,n):
    r=read(s,n);r['noise']=prior.setup(s,n)['noise']
    assert np.array_equal(digest(r['noise']),r['noise_sha'])
    g,b,private,law=inspect(r,n)
    ally=told(r)
    for j in (0,512,1024):
        assignment=g[j*8].ravel()
        for l,v in enumerate(assignment):
            other=np.arange(2*n)//n!=l//n
            addr=np.flatnonzero((assignment==v)&other&(r['lag'].ravel()==0))[0]
            assert (ally[j:j+512,l]==addr).all()
    logs,(a,v,z,q)=train(r,ally,True)
    assert np.array_equal(logs['contacts'],r['contacts'])
    assert np.array_equal(logs['chosen'],r['chosen'])
    for name,data in [('link_sha',q),('slow_sha',logs['slow']),('map_sha',a['bank'])]:
        assert np.array_equal(r[name],digest(data))
    rep,clock=bank_check(r,a)
    age=link_check(r,a,q,r['contacts'],clock,ally)
    score_check(r,a,age,q,logs['slow'],clock)
    return r,a,g,b,private,rep,clock,q,v,z,logs['slow']

def check(s,n):
    r,a,g,b,private,rep,clock,q,v,z,slow=precheck(s,n)
    p=play(r,a);x=r['x']
    assert np.array_equal(digest(p),r['digest'])
    tick=np.arange(T-1)
    ranges=[('Life',0,T),('A',0,4096),('B',4096,8192),('Return',8192,T),
            ('EarlyB',4096,4608),('EarlyReturn',8192,8704),('LateB',6144,8192),('LateReturn',10240,T)]
    windows={k:np.broadcast_to(((tick>=l)&(tick<u))[:,None,None],private[:-1].shape) for k,l,u in ranges}
    arr=(b!=np.roll(b,1,axis=0))&~private&~np.roll(private,1,axis=0)&(r['lag']>0)
    arr[::4096]=False
    early=arr.copy()
    for j in range(1,8):early[j:]|=arr[:-j]
    windows.update(Quiet=~private[:-1],Dissent=private[:-1],Arrival=arr[:-1],Early=(early&~private)[:-1],
                   Replaced=rep[:T-1].reshape(T-1,2,n))
    doc=json.loads(file(s,n).read_text())
    bridge=dict(np.load(BASE/'bridge'/path(s,n).name))
    # Reconstruct nearest dates and verify the original chosen weights.
    for i in range(0,len(clock),48):
        h=slice(i,i+48)
        peer=r['contacts'][:,0].repeat(16,0)[h]
        j=((clock[h]-r['phase'][peer])//8).clip(0)
        distance=abs(a['mid'][h][:,:,:,None]-a['mid'][j,peer][:,:,None,:])
        nearest=np.where(a['ids'][j,peer][:,:,None,:]>=0,distance,99999).argmin(-1)
        raw=np.take_along_axis(a['h'][j,peer],nearest,axis=-1)
        v[h]=center(raw,a['ids'][h]>=0)
    m=np.stack([a['h'],v,a['y']],-1)
    stats=m.swapaxes(-1,-2)@m
    for j in range(1,len(stats)):stats[j]+=.98*stats[j-1]
    w=bridge['weights']
    eq(w[0],0)
    eq(w[1:]+(stats[:-1,:,:2,:2]@w[1:,...,None])[...,0],stats[:-1,:,:2,2])
    value=(w[:,:,None,:]*m[...,:2]).sum(-1)
    value[(w==0).all(-1)]=a['h'][(w==0).all(-1)]
    ok=a['ids'][:,:,1]>=0
    sel=(a['ids']==bridge['chosen'][:,:,None])
    assert ((bridge['chosen']>=0)==ok).all()
    eq(np.where(sel,value,-np.inf).max(-1)[ok],np.where(a['ids']>=0,value,-np.inf).max(-1)[ok])
    r_alt=dict(r,chosen=r['chosen'].copy());r_alt['chosen'][0]=bridge['chosen']
    bp=play(r_alt,a)[:,0]
    assert np.array_equal(digest(bp),bridge['sha'])
    for d in range(2):
        y=np.stack([x[1:-1,d],x[2:,d]])
        loc=np.arange(n)+d*n;u=tick[:,None]-r['phase'][loc]
        t=np.maximum(0,u//8)
        f=triple(x[:-2,d])
        for method in range(12):
            if method in [9,10]:w=a['recent' if method==9 else 'fast'][t,loc]
            else:
                pick=(r['chosen'][method] if method!=11 else bridge['chosen'])[t,loc]
                w=np.where(pick[:,:,None]<0,a['recent'][t,loc],a['bank'][pick,loc])
            w[u<0]=0
            now=np.einsum('tni,tni->tn',f,w)
            after=np.einsum('tni,tni->tn',triple(now),w)
            eq(np.stack([now,after]),p[:,method,:,d] if method!=11 else bp[:,:,d])
        eq(bridge['loss'][:,d],((bp[:,:,d]-y)**2).mean((1,2)))
        costs=(p[:,:,:,d]-y[:,None])**2
        qdoc=doc[key(n,d)]
        for tag,mask in windows.items():
            target=qdoc['rows'][tag];m=mask[:,d]
            assert target['count']==m.sum()>0
            eq(target['loss'],np.einsum('hmti,ti->hm',costs,m)/m.sum())
        for method in range(4):
            other=r['contacts'][:,method].repeat(16,0)[t,loc]
            assert ((other//n)==1-d).all()
            match=(g[tick[:,None],1-d,other%n]==g[:-1,d])
            for tag,mask in windows.items():
                eq(qdoc['rows'][tag]['contact'][method],match[mask[:,d]&(u>=0)].mean())
        for e in qdoc['examples']:
            t,j=e['t'],e['i'];l=j+d*n;k=(t-r['phase'][l])//8
            addr=r['contacts'][k//16,0,l];step=(e['at']-r['phase'][addr])//8
            assert e['peer']==addr%n and e['at']==clock[k,l] and e['source']==clock[step,addr]<=e['at']<=t
            eq(e['input'],x[t,d,np.arange(j-2,j+3)%n])
            eq(e['pred'],p[:,:,t,d,j]);eq(e['incoming'],triple(p[0,:,t,d])[:,j])
            eq(e['truth'],y[:,t,j]);eq(e['message'],a['code'][0,step,addr])
            eq(e['ids'],a['ids'][k,l]);eq(e['choice'],r['chosen'][:,k,l])
            eq(e['ends'],r['length'][:,l].cumsum()[e['ids']])
            eq(e['starts'],e['ends']-r['length'][e['ids'],l])
            eq(e['own'],a['h'][k,l]);eq(e['goal'],a['y'][k,l])
            e.update(translation=q[0,k,l].tolist(),score=z[k,l].tolist(),slow=slow[0,k,l].tolist())
    (BASE/'examples'/file(s,n).name).write_text(json.dumps({k:doc[k]['examples'] for k in doc},allow_nan=False))
    print(s,n,flush=True)
if __name__=='__main__':check(*job(int(sys.argv[1])))
