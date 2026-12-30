from separate import *
from numpy.testing import assert_allclose

def check(n):
    ids=[(seed,k) for seed in SEEDS for k in range(2)]
    a=[world(*key,n) for key in ids]
    saved=[load(*key,n) for key in ids]
    ex=[]
    for seed,k in ids:
        with np.load(dest(seed,k,n)) as r:ex.append(dict(r))
    def col(key):return np.stack([r[key] for r in a],axis=1)
    x,cue,content,f,s,y=map(col,['x','cue','content','f','s','y'])
    value=np.empty_like(y)
    for i,(seed,k) in enumerate(ids):
        q=np.linalg.qr(np.random.default_rng([seed,n,64]).normal(size=(n,n)))[0]
        assert_allclose(q.T@q,np.eye(n),atol=1e-12)
        value[:,i]=(x[:,i,1:]@q.T)[:,:2]
        index=np.maximum.accumulate(np.where(f[:,i],np.arange(1,D+1),0))
        stamps=np.maximum.accumulate(np.where(s[:,i],np.arange(1,D+1),0))
        chosen=np.r_[0,index][stamps]
        assert_allclose(ex[i]['pred'][:,2],np.vstack((np.zeros(2),value[:,i]))[chosen],atol=1e-6)
    m=len(ids)
    out=np.zeros_like(y)
    v=np.stack([r['init'] for r in a])
    bottom=v[:,0].copy()
    top=v[:,1].copy()
    top[:,:,-2:]=np.eye(2)
    lower=np.zeros((m,2))
    upper=lower.copy()
    l=np.zeros((m,n+3));j=l.copy();tape=l.copy()
    for t in range(D):
        u=np.pad(x[t],((0,0),(0,2)))
        lower=np.where(f[t,:,None],np.einsum('mij,mj->mi',bottom,u),lower)
        l=np.where(f[t,:,None],u,l)
        u[:,-2:]=lower
        upper=np.where(s[t,:,None],np.einsum('mij,mj->mi',top,u),upper)
        j=np.where(s[t,:,None],l,j)
        tape=np.where(s[t,:,None],u,tape)
        out[t]=upper
        err=y[t]-upper
        b=np.einsum('mij,mi->mj',top[:,:,-2:],err)
        top=np.clip(top+(.20/n)*np.clip(err,-3,3)[:,:,None]*tape[:,None],-3,3)
        bottom=np.clip(bottom+(.20/n)*np.clip(b,-3,3)[:,:,None]*j[:,None],-3,3)
    np.testing.assert_array_equal(out.astype('f'),np.stack([r['pred'][:,1] for r in ex],axis=1))
    print(n,'Events and Both verified',flush=True)
    for mode in ['Known','Values']:
        p=5 if mode=='Known' else n+1
        w=np.zeros((2,m,p));w[:,:,0]=-1
        h=np.zeros((2,m,2))
        E=np.zeros((2,m,2,p));J=E[0].copy()
        G=np.zeros((D,m,2))
        for t in range(D):
            z=content[t] if mode=='Known' else value[t]
            for i in range(2):
                b=cue[t,:,i] if mode=='Known' else x[t]
                g=.5+.5*np.tanh(.5*np.sum(b*w[i],axis=1,keepdims=True))
                G[t,:,i]=g[:,0]
                E[i]=(1-g[:,:,None])*E[i]+((g-g*g)*(z-h[i]))[:,:,None]*b[:,None]
                h[i]=(1-g)*h[i]+g*z
                z=h[i]
            J=(1-g[:,:,None])*J+g[:,:,None]*E[0]
            out[t]=h[1]
            r=y[t]-h[1]
            if mode=='Values':r=np.clip(r,-3,3)
            for i,e in enumerate((J,E[1])):
                delta=(r[...,None]*e).sum(1)
                w[i]=np.clip(w[i]+(.075 if mode=='Known' else .075*np.sqrt(8/n))*delta,-10,10)
        if mode=='Values':
            alt=out.copy()
            altg=G.copy()
            check_values(n,x,y,ids,ex,alt,altg)
            continue
        ref=np.stack([r['pred'][:,11] for r in saved] if mode=='Known' else [r['pred'][:,0] for r in ex],axis=1)
        assert_allclose(out,ref,rtol=1e-6,atol=1e-6)
        print(n,mode,'verified')
def check_values(n,x,y,ids,ex,alt,altg):
    # Follow the saved arithmetic. Independently recompute the one-step transition from each preceding state.
    value=(x[:,:,1:].swapaxes(0,1)@np.stack([inverse(seed,n).T for seed,k in ids])).swapaxes(0,1)
    m=len(ids)
    w=np.zeros((2,m,n+1));w[:,:,0]=-1
    h=np.zeros((2,m,2));e=np.zeros((2,m,2,n+1));j=e[0].copy()
    out=np.zeros_like(y);gs=np.zeros_like(altg)
    worst=0
    for t in range(D):
        z=x[t]
        v=value[t]
        # Evaluate both forms using identical old states.
        a=.5+.5*np.tanh(.5*np.sum(w*z,axis=2))
        g=1/(1+np.exp(-np.sum(w*z,axis=2)))
        gs[t]=g.T
        a=a[...,None]
        u=np.stack((v,(1-a[0])*h[0]+a[0]*v))
        hx=(1-a)*h+a*u
        ex1=(1-a[...,None])*e+((a-a*a)*(u-h))[...,None]*z[None,:,None,:]
        jx=(1-a[1,...,None])*j+a[1,...,None]*ex1[0]
        want=w+.075*np.sqrt(8/n)*np.sum(np.stack((jx,ex1[1]))*np.clip(y[t]-hx[1],-3,3)[None,:,:,None],2)
        for i in range(2):
            e[i]=trace(e[i],h[i],v,g[i],z)
            h[i]=write(h[i],v,g[i])
            v=h[i]
        j=write(j,e[0],g[1,:,None])
        r=np.clip(y[t]-h[1],-3,3)
        for i,b in enumerate((j,e[1])):
            w[i]+=.075*np.sqrt(8/n)*np.einsum('mdp,md->mp',b,r)
        worst=max(worst,np.abs(w-want).max(),np.abs(h-hx).max(),np.abs(ex1-e).max(),np.abs(jx-j).max())
        np.clip(w,-10,10,out=w)
        out[t]=h[1]
    assert worst<1e-9
    np.testing.assert_array_equal(out.astype('f'),np.stack([r['pred'][:,0] for r in ex],1))
    np.testing.assert_array_equal(gs.astype('f'),np.stack([r['g'] for r in ex],1))
    delta=np.abs(altg-gs).max((0,2))
    record=dict(max_step=float(worst),ids=ids,peak_gate_change=delta.tolist(),saved=((out-y)**2).mean((0,2)).tolist(),alternative=((alt-y)**2).mean((0,2)).tolist())
    (BASE/f'arithmetic{n}.json').write_text(json.dumps(record))
    print(n,'Values verified, max step deviation',worst,'gate change >.01',sum(delta>.01))
    for k in range(2):
        print(k,*[np.mean(record[mode][k::2]) for mode in ['saved','alternative']])
if __name__=='__main__':check(int(sys.argv[1]))
