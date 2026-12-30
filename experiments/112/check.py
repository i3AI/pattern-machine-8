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
def manual(v,s):
    # Recompute signed evidence on one fixed 64-origin trajectory in NumPy.
    q=s[:,:162].reshape(-1,2,9,9);u,w=q[:,0],q[:,1]
    dot=lambda a,b:np.einsum('ijk,ik->ij',a,b)
    h=s[:,164:].copy();p=[];sgn=[]
    for x in v[:-1]:
        h[:,0]=x;h[:,5:]=np.roll(h[:,5:],1,axis=0)
        z=dot(u,h);sgn.append(np.where(z[:,0]<0,-1,1));z[:,0]=abs(z[:,0])
        h=dot(w,z);p.append(h[:,0]*s[:,162]+s[:,163])
    back=h*0;r=[]
    for d,b in zip((v[1:]-p)[::-1],sgn[::-1]):
        back[:,0]=s[:,162]*d
        dz=dot(w.transpose(0,2,1),back);dz[:,0]*=b
        back=dot(u.transpose(0,2,1),dz);r.append(back[:,0].copy())
        back[:,5:]=np.roll(back[:,5:],-1,axis=0)
    return np.stack(p),np.stack(r[::-1])
def verify(i,deep):
    k,n=cfg(i);a=load(i);x,start,pairs=world(i);c=cut(i)
    assert all(np.isfinite(v).all() for v in a.values())
    eq(np.sort(a['at'],axis=2),np.broadcast_to(np.arange(n),a['at'].shape))
    eq(a['flags'][4].sum(1),a['flags'][0].sum(1))
    for m in range(9):
        eq(a['state'][m,0],start)
        if m!=4:eq(a['flags'][m],a['vote'][m]>0)
        u=np.arange(n) if m in (6,7) else rng(i,24).permutation(n)
        eq(a['at'][m,0],u)
        if m==7:
            eq(a['at'][m],np.stack([(-u)%n if c[2]<=t<c[3] else u for t in range(c[-1])]))
        else:
            t,b=np.where(a['flags'][m,:-1]);p,q=pairs[t,b].T
            r=a['at'][m,:-1].copy();r[t,p],r[t,q]=r[t,q],r[t,p]
            eq(r,a['at'][m,1:])
    if deep:
        for m in (5,6):
            v=np.ascontiguousarray(x[:,a['at'][m,0]])
            p=old(v,start);err=(v[1:]-p)**2;err[c[1:]*L-1]=0
            close(err.reshape(-1,n*B).sum(1),a['loss'][m])
            close(p.reshape(-1,L,n)[:,[0,63,64,510]][:,:,np.argsort(a['at'][m,0])[:4]],a['examples'][m])
        for m in range(9):
            for j,t in enumerate(c[:-1]):
                s=a['state'][m,j].copy()
                for t0 in (t,t+1):
                    v=np.ascontiguousarray(x[t0*L:t0*L+L+1,a['at'][m,t0]])
                    close(old(v,s),meet(v,s.copy())[0])
                    pm,rm=manual(v[:65],s)
                    p,r=meet(v,s);close(pm,p[:64]);close(rm,r[:64])
                    close(((v[1:]-p)**2).reshape(8,-1).sum(1),a['loss'][m,t0*8:t0*8+8])
                    if m not in (0,1,2,3,8):continue
                    vals=[]
                    for l,h in pairs[t0]:
                        if m==8:
                            a0=v[:-1].reshape(8,64,n)
                            def calc(z):return abs((z[:,:62]*np.roll(z[:,2:],-1,axis=2)).sum((0,1))).sum()
                            alt=a0.copy();alt[:,:,[l,h]]=a0[:,:,[h,l]]
                            vals.append(calc(alt)-calc(a0));continue
                        ix=np.flatnonzero(np.arange(L)%64)
                        d=v[ix,h]-v[ix,l];rx=ix if m!=3 else ix//64*64+1+(ix%64-32)%63
                        before=d@(p[ix-1,l]-p[ix-1,h]);after=d@(r[rx,l]-r[rx,h])
                        vals.append(before*(m!=2)+after*(m!=1))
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
        idx=np.random.default_rng(922).choice(12,size=(20000,12))
        runs=np.stack([verify(i,False) for i in range(24)])
        for name,a in [('16',runs[::2]),('64',runs[1::2]),('growth',runs[1::2]-runs[::2])]:
            for j,key in enumerate(['loss','edge']):
                for m in range(9):
                    for k0,v in [(key,a[:,j,m]),('diff '+key,a[:,j,m]-a[:,j,0])]:
                        row=z[name]['A late'][k0][m];close(v,row['values'])
                        close([v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5])],[row[t] for t in ('mean','lo','hi')])
        print('All assignment histories and primary scores matched')
