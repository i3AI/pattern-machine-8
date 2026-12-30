from record import *
def destination(i):return BASE/'evidence'/f'repair{i:02d}.npz'
def branch(i):
    assert job(i)[-1]==1
    env=world(i);p=population(env);r=controller(env,p['msg'],p['full'],True)
    x,mask,gain,goal,cmd,eta,noise,change,proj,w=env
    n=len(gain);truth=gain[:,-1];anchor=p['full'][:,:,0];m=p['msg'][:,:,0]
    t0=3456;s0=slice(1024,1536);cal=slice(2944,t0)
    design=np.concatenate([truth,np.ones((n,D,1))],-1)
    X=design[:,s0];xt=X.transpose(0,2,1)
    A=np.linalg.solve(xt@X+np.eye(7),xt@anchor[:,s0])
    targets=design[:,cal]@A
    Y=anchor[:,cal];pair=np.stack([targets,np.roll(targets,173,1)],1)
    C=Y[:,None].swapaxes(-1,-2)@pair
    U,_,V=np.linalg.svd(C)
    Q=np.concatenate([U@V,np.tile(np.eye(6),(n,1,1,1))],axis=1)
    # Repeat the original reader's fits without later feedback.
    level,reader=Bank(n,6,6),Bank(n,6,6)
    history=np.concatenate([np.zeros((n,1,6)),r['y'][:,:G-1,0]],1)
    for t in range(0,G,B):
        j=slice(t,t+B);u=r['action'][:,j,0];y=r['y'][:,j,0];b=level(history[:,j])
        q=reader(anchor[:,j])
        level.observe(history[:,j],y-u*q)
        reader.observe(anchor[:,j],q+u*(y-b-u*q))
    offsets=level.w[:,:1]
    rotated=m[:,None,t0:]@Q
    pred=rotated@reader.w[:,None,1:]+reader.w[:,None,:1]
    pred=pred.swapaxes(1,2)
    state=np.repeat(r['state'][:,t0,0:1],3,1)
    action=decide(pred*(goal[:,-1,t0:,None]-offsets[:,None]),pred**2)
    y=np.empty_like(pred);states=np.empty_like(pred)
    for k in range(t0,D):
        j=k-t0;states[:,j]=state
        state,y[:,j]=prior.old.step(1-w,state,truth[:,k,None]*action[:,j],noise[1][k],eta[:,-1,k,None])
    np.testing.assert_allclose(pred[:,:,2],r['slope'][:,t0:,0],atol=1e-10)
    np.testing.assert_equal(action[:,:,2],r['action'][:,t0:,0])
    np.testing.assert_equal(y[:,:,2],r['y'][:,t0:,0])
    plus,minus=[prior.old.step(1-w,states,truth[:,t0:,None]*q,noise[1][t0:].transpose(1,2,0,3,4),eta[:,-1,t0:,None])[1] for q in (1,-1)]
    cost=mse(y-goal[:,-1,t0:,None]);effect=mse(pred-(plus-minus)*.5)
    # Orthogonal optimum and independent reconstruction of both calibration and trajectories.
    import audit
    audit.check(Q.swapaxes(-1,-2)@Q,np.tile(np.eye(6),(n,3,1,1)))
    polar=Q[:,:2].swapaxes(-1,-2)@C
    audit.check(polar,polar.swapaxes(-1,-2));assert np.linalg.eigvalsh(polar).min()>-1.e-8
    for b in range(n):
        l=np.linalg.lstsq(np.vstack([X[b],np.eye(7)]),np.vstack([anchor[b,s0],np.zeros((7,6))]),rcond=None)[0]
        audit.check(l,A[b])
    audit.exact(action,audit.choose(pred,offsets[:,None],goal[:,-1,t0:,None]))
    init=np.repeat(r['state'][:,t0,0:1],3,1)
    for k in range(t0,D):
        init,actual=audit.physical(1-w,init,truth[:,k,None]*action[:,k-t0],noise[1][k].transpose(1,2,0,3),eta[:,-1,k,None])
        audit.check(y[:,k-t0],actual)
    np.savez_compressed(destination(i),A=A,Q=Q,C=C,action=action,cost=cost,effect=effect,
        pred=pred.astype('f'),y=y.astype('f'),goal=goal[:,-1,t0:],early=m[:,t0:],target=targets,calibration=Y)
    print('repair',i,flush=True)
if __name__=='__main__':branch(int(sys.argv[1]))
