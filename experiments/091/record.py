"""Replay the compact trajectories without access to post-freeze measurements."""
from run import *
def file(i):return BASE/'evidence'/f'{i:02d}.npz'
def data(i):
    with np.load(file(i)) as a:return dict(a)
def mse(y):return (y*y).mean(-1)
def calculate(i,env,p,r):
    full=p['full'][:,:,:12]
    goal=env[3][:,-1];g=env[2][:,-1]
    a,b=r['base'],r['slope']
    cost=mse(r['y']-goal[:,:,None])
    effect=mse(b-(r['plus']-r['minus'])/2)
    both=(mse(a+b-r['plus'])+mse(a-b-r['minus']))/2
    s=len(g)
    v=full.swapaxes(1,2)
    x=np.concatenate([v,np.ones_like(v[...,:1])],-1)
    def coeff(t):
        h=x[:,:,t-512:t]
        return np.linalg.solve(h.swapaxes(-1,-2)@h+np.eye(7),h.swapaxes(-1,-2)@g[:,None,t-512:t])
    w=coeff(G)
    old=mse((x[:,:,G:]@w).swapaxes(1,2)-g[:,G:,None])
    fresh=[]
    for t in range(G,D,128):
        fresh.append(mse((x[:,:,t:t+128]@coeff(t)).swapaxes(1,2)-g[:,t:t+128,None]))
    raw=dict(cost=cost,effect=effect,both=both,spread=p['spread'],power=p['power'],old=old,
        fresh=np.concatenate(fresh,1),source=p['sourceCost'].mean(1)[:,:,None])
    agg={k:q.reshape(s,-1,128,q.shape[-1]).mean(2) for k,q in raw.items()}
    # Keep the original extrema as well as fixed times, including the worst case.
    diff=cost[:,2816:,0]-cost[:,2816:,12]
    times=np.column_stack([np.broadcast_to([1504,1536,2176,2815,2816,2944,3456,4095],(s,8)),
                           diff.argmax(1)+2816,diff.argmin(1)+2816])
    idx=(np.arange(s)[:,None],times)
    snap={name:x[idx] for name,x in dict(goal=goal,msg=p['msg'],full=full,**{k:r[k] for k in ['base','slope','action','y','plus','minus']}).items()}
    return dict(**agg,**snap,times=times)
def verify(i):
    env=world(i);p=population(env)
    r=controller(env,p['msg'],p['full'],True)
    z=read(i)
    for k,x in compact(env,p,r).items():assert np.array_equal(x,z[k]),k
    for k in ('msg','full','action','base','slope'):
        q={**p,**r}[k];assert np.array_equal(q[:,:,0],q[:,:,-1]),k
    assert not r['action'][:,G:,12].any()
    for k in ('action','y','base','slope'):
        q=r[k]
        for j in [6,9]:assert np.array_equal(q[:,:G+B,:3],q[:,:G+B,j:j+3]),k
    a=calculate(i,env,p,r)
    if i%8==0:
        seeds,n,c,_=job(i)
        base=prior.run(seeds[0],n,c)
        np.testing.assert_equal(base['teachers'],p['teachers'][0])
        for key in ['action','y']:np.testing.assert_allclose(base[key][:,0],r[key][0,:,0],atol=1e-8)
        for key in ['effect','cost','both']:np.testing.assert_allclose(base[key][:,0].reshape(-1,128).mean(1),a[key][0,:,0],atol=1e-8)
        print('062 matched',i,flush=True)
    np.savez_compressed(file(i),**a)
    print('replayed',i,flush=True)
if __name__=='__main__':verify(int(sys.argv[1]))
