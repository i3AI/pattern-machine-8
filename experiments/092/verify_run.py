from run import *
# Reuse the independent Cholesky and physical reconstructions of 091.
import sys
sys.path.insert(0,str(HERE.parent/'091'))
origin=sys.modules.pop('run')
from audit import AuditBank,physical,choose,traj,exact,check
sys.modules.pop('record',None)
sys.modules['run']=origin
sys.path.pop(0)
def verify(i):
    env,h,p,f,r=simulate(i,True)
    z=read(i)
    for k,a in compact(env,h,p,f,r).items():exact(a,z[k])
    seeds,n,c,scene=job(i)
    x,mask,gain,goal,cmd,eta,noise,change,proj,w=env
    s=len(seeds)
    # The reference and the paired generator use the same random draws.
    for j,seed in enumerate(seeds):
        a=old.inputs(seed,n,c,scene=='Together')
        for k in [1,3,4,5]:exact(a[k],env[k][j])
        for k in [0,1]:exact(a[6][k],noise[k][:,:,j])
        exact(a[2][-1],gain[j,-1])
        for k in range(n):
            end=a[7][k] if scene=='Local' else D
            exact(a[0][k,:end],x[j,k,:end]);exact(a[2][k,:end],gain[j,k,:end])
        truth=gain[j,-1,:,:3]@np.linalg.inv(a[8][0,-1,:3].T)
        expected=truth@h[-1][j].T
        if scene=='Local':expected[2816:]*=-1
        check(expected,h[0][j])
    target=np.repeat([2816]*3 if scene=='Together' else ([D]*3 if scene=='Local' else CHANGES),n//3)
    exact(np.sort(change,axis=1),np.tile(target,(s,1)))
    if scene=='Local':
        e=world(i-8);hh=origin.helper(i-8)
        for k in [0,2]:exact(env[k][:,:,:2816],e[k][:,:,:2816])
        for k in range(1,6):exact(h[k],hh[k])
        exact(h[0][:,:2816],hh[0][:,:2816]);exact(h[0][:,2816:],-hh[0][:,2816:])
    if i%4==0:
        ref=old.controller(env,p['msg'],p['full'],True)
        for k in ['action','y','base','slope']:check(r[k][:,:,1],ref[k][:,:,0])
        if scene!='Local':
            lib=old.prior.run(seeds[0],n,c) if scene=='Stagger' else None
            if lib is not None:
                exact(lib['teachers'],p['teachers'][0])
                check(lib['action'][:,0],r['action'][0,:,1])
    if REPEAT:
        with np.load(HERE/'runs'/f'{i:02d}.npz') as original:
            for key in ['teachers','trace','input_sha','change','weights','sources_msg_sha','sources_full_sha']:
                exact(z[key],original[key])
            exact(z['action'][:,:,[1,5]],original['action'][:,:,[1,5]])
            exact(z['helper'][:,:32],original['helper'][:,:32])
            exact(z['helper'][:,32:64],original['helper'][:,:32])
    g,u,commands,he,eps,_=h
    helper=z['helper']
    _,obs=traj(w,helper,g[:,:,None],eps,he[:,:,None])
    check(obs,f['levels']);exact(helper[:,:,2],np.zeros_like(helper[:,:,2]))
    check(obs[:,:,:2].sum(-1),z['receipts'])
    total=AuditBank(s*2,36,1);back=AuditBank(s*2,6,6)
    reader=AuditBank(s,6,6);lev=AuditBank(s,6,6)
    acts=z['action']
    st,y=traj(1-w,acts,gain[:,-1,:,None],noise[1],eta[:,-1,:,None])
    check(y,r['y']);check(st,r['state'])
    prev=np.zeros((s,D,6));prev[:,1:G+1]=y[:,:G,0]
    def bat(v):return v.swapaxes(1,2).reshape(2*s,B,6)
    def split(v):return v.reshape(s,2,B,6).swapaxes(1,2)
    for t in range(0,D,B):
        j=slice(t,t+B);k=t//B
        if t==G:
            lock=total.w[::2,:36].copy()
            shadow=copy.deepcopy(total)
        check(total.w,np.roll(z['total'][k],-1,axis=1))
        check(back.w,np.roll(z['reverse'][k],-1,axis=1))
        early=bat(p['msg'][:,j,:2]);full=bat(p['full'][:,j,:2])
        weight=total.w[:,:36].reshape(-1,6,6)
        v=early@weight
        check(v,bat(f['slopes'][:,j]))
        a=bat(helper[:,j,:2])
        if t and not (REPEAT and t==32):exact(a,choose(v,0,np.repeat(u[:,j],2,axis=0)))
        else:exact(a,np.repeat(commands,2,0))
        def product(b,c):return np.einsum('ntj,ntk->ntjk',b,c).reshape(-1,B,36)
        check(total(product(early,a)).reshape(s,2,B).transpose(0,2,1),f['forecast'][:,j])
        messages=np.repeat(early[::2,:,None],6,axis=2)
        if t>=G:
            check(shadow.w[::2],np.roll(z['shadow'][k-G//B],-1,axis=1))
            d=split(back(v));messages[:,:,0]=d[:,:,0];messages[:,:,4]=d[:,:,1]
            for m,wt in [(2,lock),(3,shadow.w[::2,:36])]:
                messages[:,:,m]=early[::2]@wt.reshape(s,6,6)@back.w[::2,:6]+back.w[::2,None,6]
        else:
            back.put(full@weight,np.repeat(full[::2],2,axis=0))
        if t:
            sl=slice(t-B,t)
            z0=bat(p['full'][:,sl,:2]);a0=bat(helper[:,sl,:2])
            delivered=obs[:,sl,:2].sum(-1).transpose(0,2,1).reshape(2*s,B,1)
            total.put(product(z0,a0),delivered)
            if t>=G:shadow.put(product(z0[:,(np.arange(B)-13)%B],a0),delivered)
        check(messages,f['msg'][:,j])
        slope=reader(messages.reshape(s,-1,6)).reshape(s,B,6,6)
        base=lev(prev[:,j])
        check(base[:,:,None]+np.zeros_like(slope),r['base'][:,j])
        check(slope,r['slope'][:,j])
        choice=choose(slope,base[:,:,None],goal[:,-1,j,None])
        if not t:choice[:]=cmd[:,-1,:,None]
        if t>=G:choice[:,:,5]=0
        exact(choice,acts[:,j])
        if t<G:
            b=acts[:,j,0];m=full[::2];q=reader(m);o=y[:,j,0]
            lev.put(prev[:,j],o-b*q)
            reader.put(m,np.where(b==0,q,b*(o-base)))
    pos,neg=[physical(1-w,st,gain[:,-1,:,None]*v,noise[1].transpose(2,0,3,1,4),eta[:,-1,:,None])[1] for v in [1,-1]]
    check(pos,r['plus']);check(neg,r['minus'])
    def loss(v):return (v*v).mean(-1)
    metrics=dict(cost=loss(y-goal[:,-1,:,None]),effect=loss(r['slope']-.5*(pos-neg)),
        helperCost=loss(obs-u[:,:,None]),totalLoss=(f['forecast']-z['receipts'])**2,zero=z['receipts']**2)
    out={}
    for key,v in metrics.items():
        out[key]=v.reshape(s,32,128,-1).mean(2)
        check(out[key],np.stack([a.mean(1) for a in np.split(v,32,axis=1)],axis=1))
    diff=metrics['cost'][:,2816:,0]-metrics['cost'][:,2816:,1]
    times=np.column_stack((np.tile([1504,1536,2176,2815,2816,2944,3456,4095],(s,1)),diff.argmax(1)+2816,diff.argmin(1)+2816))
    ix=(np.arange(s)[:,None],times)
    for name,v in dict(msg=f['msg'],goal=goal[:,-1],base=r['base'][:,:,0],slope=r['slope'],action=acts,y=y,
                       plus=pos,minus=neg,helper=helper,levels=obs,requests=u,forecast=f['forecast'],
                       slopes=f['slopes'],inputs=p['msg'][:,:,:2]).items():out[name]=v[ix]
    np.savez_compressed(BASE/'evidence'/f'{i:02d}.npz',times=times,**out)
    print('verified',i,flush=True)
if __name__=='__main__':verify(int(sys.argv[1]))
