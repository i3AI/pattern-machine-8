from run import *
import json
eq=np.testing.assert_array_equal
close=lambda a,b:np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
def old(x,state):
    n=len(state);out=np.empty((len(x)-1,n));slots=np.full(len(x),-1,'i')
    f=ct.CDLL(str(BASE.parent/'105'/'query.so')).train105
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*6;f.restype=None
    f(n,len(out),3,None,x.ctypes.data,state.ctypes.data,out.ctypes.data,slots.ctypes.data,None)
    return out
def manual(v,s,m=1):
    # Recompute signed evidence on one fixed 64-origin trajectory in NumPy.
    q=s[:,:162].reshape(-1,2,9,9);u,w=q[:,0],q[:,1]
    dot=lambda a,b:np.einsum('ijk,ik->ij',a,b)
    h=s[:,164:].copy();p=[];sgn=[]
    for x in v[:-1]:
        h[:,0]=x;h[:,5:]=np.roll(h[:,5:],1,axis=0)
        z=dot(u,h);sgn.append(np.where(z[:,0]<0,-1,1));z[:,0]=abs(z[:,0])
        h=dot(w,z);p.append(h[:,0]*s[:,162]+s[:,163])
    back=h*0;r=[]
    p=np.stack(p)
    src={0:v[1:],2:p,3:np.roll(v[1:],31,axis=0)}.get(m,v[1:]-p)
    for d,b in zip(src[::-1],sgn[::-1]):
        back[:,0]=s[:,162]*d
        dz=dot(w.transpose(0,2,1),back);dz[:,0]*=b
        back=dot(u.transpose(0,2,1),dz);r.append(back[:,0].copy())
        back[:,5:]=np.roll(back[:,5:],-1,axis=0)
    return np.stack(p),np.stack(r[::-1])
def verify(i,deep):
    k,n=cfg(i);a=load(i);x,start,pairs=world(i);c=cut(i)
    assert all(np.isfinite(v).all() for v in a.values())
    eq(np.sort(a['at'],axis=2),np.broadcast_to(np.arange(n),a['at'].shape))
    f=a['flags'];g=rng(i,26)
    eq(f[6],np.stack([g.permutation(z) for z in f[0]]))
    for j,mask in enumerate(f[0]):
        order=sorted(range(n//2),key=lambda b:-a['vote'][5,j,b])
        eq(np.where(f[5,j])[0],np.sort(order[:int(sum(mask))]))
    for m in range(10):
        eq(a['state'][m,0],start)
        if m not in (5,6):eq(a['flags'][m],a['vote'][m]>0)
        u=np.arange(n) if m==9 else rng(i,24).permutation(n)
        eq(a['at'][m,0],u)
        if m==9:
            eq(a['at'][m],np.stack([(-u)%n if c[2]<=t<c[3] else u for t in range(c[-1])]))
        else:
            t,b=np.where(a['flags'][m,:-1]);p,q=pairs[t,b].T
            r=a['at'][m,:-1].copy();r[t,p],r[t,q]=r[t,q],r[t,p]
            eq(r,a['at'][m,1:])
    for m in (0,1):
        for j,t in enumerate([u+d for u in (0,c[2]) for d in (0,32,64,96)]):
            s=a['pre'][m,j];v=np.ascontiguousarray(x[t*L:t*L+65,a['at'][m,t]])
            u=v.copy();l,h=pairs[t,0];u[1:64,l]=v[1:64,h];u[1:64,h]=v[1:64,l]
            p,ro=manual(v,s,0);_,re=manual(v,s,1);q,_=manual(u,s,1)
            e=u[1:]-v[1:];d=u[:-1]-v[:-1]
            val=np.sum((q*(u[1:]-.5*q))-(p*(v[1:]-.5*p)))
            coeff=lambda r:np.sum(e*p+d*r)
            vals=[val,coeff(re),coeff(ro),.5*np.sum(q*q-p*p),np.sum((ro-re)*d),np.sum(e*(q-p)),np.sum(v[1:]*(q-p))-np.sum(ro*d)]
            close(vals,a['probes'][m,j])
    if deep:
        for m in (7,):
            v=np.ascontiguousarray(x[:,a['at'][m,0]])
            p=old(v,start);err=(v[1:]-p)**2;err[c[1:]*L-1]=0
            close(err.reshape(-1,n*B).sum(1),a['loss'][m])
            close(p.reshape(-1,L,n)[:,[0,63,64,510]][:,:,np.argsort(a['at'][m,0])[:4]],a['examples'][m])
        for m in range(10):
            for j,t in enumerate(c[:-1]):
                s=a['state'][m,j].copy()
                for t0 in (t,t+1):
                    v=np.ascontiguousarray(x[t0*L:t0*L+L+1,a['at'][m,t0]])
                    close(old(v,s),meet(v,s.copy())[0])
                    pm,rm=manual(v[:65],s,m)
                    p,r=meet(v,s,m);close(pm,p[:64]);close(rm,r[:64])
                    close(((v[1:]-p)**2).reshape(8,-1).sum(1),a['loss'][m,t0*8:t0*8+8])
                    if m not in (0,1,2,3,4,5,8):continue
                    vals=[]
                    for l,h in pairs[t0]:
                        if m==8:
                            a0=v[:-1].reshape(8,64,n)
                            def calc(z):return abs((z[:,:62]*np.roll(z[:,2:],-1,axis=2)).sum((0,1))).sum()
                            alt=a0.copy();alt[:,:,[l,h]]=a0[:,:,[h,l]]
                            vals.append(calc(alt)-calc(a0));continue
                        ix=np.flatnonzero(np.arange(L)%64)
                        d=v[ix,h]-v[ix,l];rx=ix
                        before=d@(p[ix-1,l]-p[ix-1,h]);after=d@(r[rx,l]-r[rx,h])
                        vals.append(before+after*(m!=4))
                    close(vals,a['vote'][m,t0])
        print('Original training and signed votes matched',i,flush=True)
    order=a['at'][:,96:128].astype(int)
    edge=np.mean(np.roll(order,1,axis=2)==(order-1)%n,axis=(1,2))
    return np.stack([a['loss'][:,768:1024].sum(1)/n/(16384-1),edge])
if __name__=='__main__':
    if '--deep' in sys.argv:
        for i in map(int,sys.argv[2:]):verify(i,True)
    else:
        z=json.loads((BASE/'summary.json').read_text())
        idx=np.random.default_rng(923).choice(12,size=(20000,12))
        runs=np.stack([verify(i,False) for i in range(24)])
        for name,a in [('16',runs[::2]),('64',runs[1::2]),('growth',runs[1::2]-runs[::2])]:
            for j,key in enumerate(['loss','edge']):
                for m in range(10):
                    for k0,v in [(key,a[:,j,m]),('diff '+key,a[:,j,m]-a[:,j,0])]:
                        row=z[name]['A late'][k0][m];close(v,row['values'])
                        close([v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5])],[row[t] for t in ('mean','lo','hi')])
        print('All assignment histories and primary scores matched')
