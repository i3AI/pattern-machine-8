"""Independent NumPy graph, using recursion over the block instead of a clock."""
from run import *
from numpy.testing import assert_allclose as close
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('old105',BASE.parent/'105'/'run.py')
old=module_from_spec(spec);spec.loader.exec_module(old)
def reference(m,x,init,cut=-1,objective=None):
    n=x.shape[1];top=depth(m)
    sizes=[n>>l for l in range(top+1)]
    w=np.split(init[:sum(sizes)],np.cumsum(sizes)[:-1])
    q=[z[:,:162].reshape(-1,2,9,9) for z in w]
    hist=[[z[:,170:179],z[:,179:188]] for z in w]
    stats=np.zeros((2,9));events=[]
    records=[[] for _ in w]
    def mat(r,u):return (r@u[...,None])[...,0]
    def event(level):
        s=hist[level];a=len(s)-2
        down=s[-(2 if m==6 else 1)][:,4]
        if level!=top:
            down=hist[level+1][-1][:,2*(a%2):2*(a%2)+2].reshape(-1)
            if objective is not None and m==2:down=objective[1][level][a]
            if cut==level:down=np.zeros_like(down)
        if level:
            child=hist[level-1]
            event(level-1);event(level-1)
            low=np.column_stack([child[-2][:,4].reshape(-1,2),child[-1][:,4].reshape(-1,2)])
        else:low=np.column_stack([x[a],s[-1][:,1:4]])
        u=np.column_stack([low,down,np.roll(s[-1][:,5:],1,axis=0)])
        def fold(inp):
            z=mat(q[level][:,0],inp)
            return mat(q[level][:,1],np.column_stack([abs(z[:,0]),z[:,1:]])),z
        y,z=fold(u);s.append(y)
        alt=u.copy();alt[:,4]=0
        v=fold(alt)[0][:,4]
        g=q[level][:,1,4]*q[level][:,0,:,4]
        g[:,0]*=np.where(z[:,0]<0,-1,1)
        records[level].append((v,g.sum(1),down))
        events.append((level,a,u,z))
    for _ in range(64>>top):event(top)
    pred=np.stack(hist[0][2:])[:,:,0]*w[0][:,162]+w[0][:,166]
    if cut>=0:return pred
    delta=[np.zeros_like(h) for h in hist];grad=[np.zeros_like(z) for z in w]
    def head(l,count,width,tgt):
        state=np.asarray(hist[l][2:2+count])[:,:,:width]
        gain=w[l][:,162:162+width]
        forecast=state*gain+w[l][:,166:166+width]
        err=tgt-forecast
        grad[l][:,162:162+width]=(err*state).sum(0)
        grad[l][:,166:166+width]=err.sum(0)
        delta[l][2:2+count,:,:width]=err*gain
        return forecast,-.5*np.sum(err**2)
    _,value=head(0,64,1,x[1:,:,None])
    targets=[None]
    for l in range(1,top+1):
        def regroup(z):
            return z.reshape(-1,2,sizes[l],2).transpose(0,2,1,3).reshape(-1,sizes[l],4)
        actual=regroup(np.stack(hist[l-1][4:])[:,:,4])
        removed,d=[regroup(np.stack(z)) for z in list(zip(*records[l-1][2:]))[:2]]
        u=np.stack(hist[l][2:-1])[:,:,:4];gain=w[l][:,162:166]
        targets.append(removed if m==3 else actual)
        if m in (1,2,3):
            p,change=head(l,len(actual),4,targets[l] if objective is None else objective[0][l])
            value+=change
        else:p=u*gain+w[l][:,166:170]
        stats[l-1]=[actual.size,*[a.sum() for a in
            [actual**2,removed**2,(actual-removed)**2,d**2,d*gain,(actual-p)**2,(removed-p)**2,u**2]]]
    if objective is not None:return value
    for l,a,u,z in reversed(events):
        dz=mat(q[l][:,1].transpose(0,2,1),delta[l][a+2])
        g=grad[l][:,:162].reshape(-1,2,9,9)
        sign=np.ones_like(z);sign[z[:,0]<0,0]=-1
        g[:,1]+=delta[l][a+2][:,:,None]*(z*sign)[:,None,:]
        dz*=sign
        g[:,0]+=dz[:,:,None]*u[:,None,:]
        dx=mat(q[l][:,0].transpose(0,2,1),dz)
        delta[l][a+1,:,5:]+=np.roll(dx[:,5:],-1,axis=0)
        if l==top:delta[l][a+(0 if m==6 else 1),:,4]+=dx[:,4]
        elif m!=2:delta[l+1][a//2+1,:,2*(a%2):2*(a%2)+2]+=dx[:,4].reshape(-1,2)
        if not l:delta[0][a+1,:,1:4]+=dx[:,1:4]
        else:delta[l-1][2*a+2:2*a+4,:,4]+=dx[:,:4].reshape(-1,2,2).transpose(1,0,2).reshape(2,-1)
    updated=[]
    for l,z in enumerate(w):
        step=z.copy();h=64>>l
        if m!=4 or l==0:
            g=grad[l][:,:162].reshape(-1,2,9,9)
            scale=.1/np.maximum(h,2*np.linalg.norm(g,axis=(-2,-1),keepdims=True))
            a=g@q[l].transpose(0,1,3,2);matr=scale*(a-a.transpose(0,1,3,2))
            step[:,:162]=np.linalg.solve(np.eye(9)-matr,(np.eye(9)+matr)@q[l]).reshape(-1,162)
            step[:,162:170]+=.2*(grad[l][:,162:170]/h).clip(-.5,.5)
        step[:,170:]=np.column_stack(hist[l][-2:])
        updated.append(step)
    return pred,stats,np.concatenate(updated),np.concatenate(grad),(targets,[[v[2] for v in z] for z in records])
def validate(i):
    k,n=cfg(i);x,s=world(i);init=initial(i,s)
    for m in range(8):
        p,z,a,h=tower(x[:193],init,m,[0,1,2],[0,1,2,3])
        for j in (0,1):
            b=x[64*j:64*j+65]
            r,stats,next_state,grad,fixed=reference(m,b,h[j])
            close(p[64*j:64*j+64],r,atol=1e-11)
            close(z[j],stats,atol=1e-9,rtol=1e-11)
            close(h[j+1],next_state,atol=1e-11,rtol=1e-11)
            if j==1:
                dr=np.random.default_rng(200+m).normal(size=h[j].shape)
                dr[:,170:]=0;dr/=np.linalg.norm(dr)
                def f(a):return reference(m,b,h[j]+a*dr,objective=fixed)
                close((f(1e-6)-f(-1e-6))/2e-6,(grad*dr).sum(),rtol=2e-5,atol=2e-6)
            for l in range(depth(m)):
                close(a[j,l],reference(m,b,h[j],l),atol=1e-11)
        q=tower(x[:193],init,m,[],[3])
        np.testing.assert_array_equal(q[0],p);np.testing.assert_array_equal(q[3][0],h[-1])
    f=np.zeros((192,n),'u1')
    orig,_=old.train(3,x[:193],s,f,np.array([0]))
    np.testing.assert_array_equal(orig,p)
    print('Independent updates, cut and 105 comparison verified at',n,flush=True)
if __name__=='__main__':
    for i in (0,1):validate(i)
