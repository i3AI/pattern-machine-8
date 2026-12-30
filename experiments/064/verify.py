"""Step-by-step audit. Compare every nonlinear transition starting from its actual pre-update state."""
from separate import *
from pm8.mixed_hold import Pair

def check(x,y,tol=2e-9):
    np.testing.assert_allclose(x,y,atol=tol,rtol=tol)
def diff(*pairs):
    return max(np.max(np.abs(a-b)) for a,b in pairs)
def reconstruct(a):
    m=len(a)
    x,y=[np.stack([r[k] for r in a],1) for k in ['x','y']]
    z=np.concatenate([x,np.vstack((np.zeros_like(x[:1,:,1:]),x[:-1,:,1:]))],-1)
    p=z.shape[2]
    gram=np.tile(np.eye(p),(m,1,1))
    rhs=np.zeros((m,p,2))
    pred=np.empty_like(y)
    for t in range(0,D,64):
        l=np.linalg.cholesky(gram)
        w=np.linalg.solve(l.swapaxes(1,2),np.linalg.solve(l,rhs))
        j=slice(t,t+64)
        pred[j]=np.einsum('tmp,mpk->tmk',z[j],w)
        block=z[j].swapaxes(0,1)
        gram+=block.transpose(0,2,1)@block
        rhs+=block.transpose(0,2,1)@y[j].swapaxes(0,1)
    return pred

def basis(x,old,z,v):
    w,V,h,E,L=old
    g=1/(1+np.exp(-np.einsum('mik,mk->mi',w,x)))
    u=np.concatenate((np.broadcast_to(x[:,None],(*g.shape,x.shape[-1])),z),2)
    proposal=(V@u[...,None])[...,0]
    a=g[...,None]
    h1=(1-a)*h+a*proposal
    E1=(1-a[...,None])*E+(a*(1-a)*(proposal-h))[...,None]*x[:,None,None]
    L1=(1-a)*L+a*u
    return g,h1,E1,L1
def undo(x):
    return x.w,x.v,x.h,x.e,x.l
def verify(n):
    ids=[(s,k) for s in SEEDS for k in range(2)]
    a=[world(s,k,n) for s,k in ids]
    rows=[load(s,k,n) for s,k in ids]
    stack=lambda key:np.stack([r[key] for r in a],1)
    stored=lambda key:np.stack([r[key] for r in rows],1)
    m=len(a);p=stored('pred')
    x,y,f,s=map(stack,('x','y','f','s'))
    for key in ['y','f','s']:np.testing.assert_array_equal(stored(key),stack(key))
    assert np.array_equal(p[1:,:,9],y[:-1].astype('f')) and not p[0,:,9].any() and not p[:,:,10].any()
    check(reconstruct(a),p[:,:,8],1e-6)
    check(p[:S,:,7],p[:S,:,0])
    g=stored('g');memory=stored('memory');lo=stored('lo');hi=stored('hi')
    model=Pair(np.stack([r['init'] for r in a]))
    zeros=np.zeros((m,5,2))
    worst=0
    def grad(z,g,l,error):
        dw=np.sum(g*error[:,:,:,None],axis=2)
        dv=error[:,:,:,None]*l[:,:,None]
        return (np.clip(z.w+dw*(.075*np.sqrt(8/n)),-10,10),
                np.clip(z.v+dv*(.2/n),-3,3))
    for t in range(D):
        if t%512==0:
            for z,snap in [(model.lower,lo),(model.upper,hi)]:
                check(z.w,snap[t//512,:,:,:n+1])
                check(z.v.reshape(m,z.w.shape[1],-1),snap[t//512,:,:,n+1:])
        if t==S:
            model.keep()
            w=hi[S//512,:,0,:n+1].copy()
            v=hi[S//512,:,0,n+1:].reshape(m,2,-1)
            old=model.upper.h[:,0].copy()
        z=x[t]
        b,u=model.lower,model.upper
        gf,bh,be,bl=basis(z,undo(b),zeros,None)
        zlink=np.zeros_like(u.h)
        zlink[:,:4]=bh[:,:4]
        gs,uh,ue,ul=basis(z,undo(u),zlink,None)
        a0=gs[:,:2,None]
        jt=(1-a0[...,None])*model.E+a0[...,None]*be[:,:2]
        qt=(1-a0)*model.L+a0*bl[:,:2]
        expected=uh.copy()
        expected[:,4]=(bh[:,4]+uh[:,4])/np.sqrt(2)
        cut=(1-gs[:,0,None])*u.h[:,0]+gs[:,0,None]*np.einsum('mdp,mp->md',u.v[:,0,:,:-2],z)
        if t>=S:
            amount=1/(1+np.exp(-np.sum(w*z,1,keepdims=True)))
            old=(1-amount)*old+amount*np.einsum('mdp,mp->md',v,np.column_stack((z,bh[:,0])))
        out,c,o,fg,sg=model.issue(z)
        worst=max(worst,diff((out,expected),(c,cut),(o,expected[:,0] if t<S else old),(fg,gf),(sg,gs),
                    (model.E,jt),(model.L,qt),(b.e,be),(b.l,bl),(u.e,ue),(u.l,ul),(b.h,bh),(u.h,uh)))
        assert np.array_equal(out.astype('f'),p[t,:,:6]) and np.array_equal(c.astype('f'),p[t,:,6]) and np.array_equal(o.astype('f'),p[t,:,7])
        assert np.array_equal(b.h[:,0].astype('f'),memory[t]) and np.array_equal(np.column_stack((fg,sg)).astype('f'),g[t])
        err=y[t,:,None]-expected
        err[:,4]/=np.sqrt(2)
        lower=np.zeros_like(b.h)
        lower[:,:3]=(u.v[:,:3,:,-2:].swapaxes(-1,-2)@err[:,:3,:,None])[...,0]
        lower[:,2]*=gs[:,2,None]
        lower[:,4]=err[:,4]
        be[:,:2]=jt;bl[:,:2]=qt
        bw,bv=grad(b,be,bl,np.clip(lower,-3,3))
        uw,uv=grad(u,ue,ul,np.clip(err,-3,3))
        uv[:,1,:,:-2]=0
        model.learn(y[t])
        worst=max(worst,diff((b.w,bw),(b.v,bv),(u.w,uw),(u.v,uv)))
    print(n,'all main forecasts, largest local discrepancy',worst)
    assert worst<1e-8
if __name__=='__main__':verify(int(sys.argv[1]))
