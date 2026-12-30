from score import *
def eq(x,y):
    np.testing.assert_allclose(x,y,atol=1e-9,rtol=0)
def inspect(i,m):
    k,o,d=config(i);x,pol=world(k,o,d);a=load(i)
    p,table,ledger,log=compute(k,o,d,x,m,True)
    eq(p[a['t']][:,SITES],a['p'][m])
    err=x[1:]-p
    wrong=(p[:,[0,6]]>=0)!=(x[1:,[0,6]]>=0)
    err[64*CUT[1:]-1]=0;wrong[64*CUT[1:]-1]=False
    eq((err**2).reshape(NB,64,16).sum(1),a['loss'][m])
    eq(wrong.reshape(NB,64,2).sum(1),a['wrong'][m])
    t=64*4+39;xx=x.copy();xx[t:]*=-1
    eq(compute(k,o,d,xx,m,n=5)[0][:t],p[:t])
    if m==8:return
    if m>=6: # Compare to the old kernel on this full lifetime.
        f=ct.CDLL(str(BASE/'fold.so')).wait_unit
        v=np.zeros_like(p)
        args=(x,init(k,m)[:,0].copy(),np.ones_like(p),np.zeros(NB,'b'),v,
            np.empty((NB,160)),np.empty((NB,16,2)),np.empty((NB,4)),None)
        f.argtypes=[ct.c_int]*4+[ct.c_void_p]*len(args);f.restype=None
        f(m-4,NB,0,d,*(q.ctypes.data if q is not None else None for q in args))
        eq(v,p)
    for b in (0,100,769,840,1627,1700,2429):
        op=log[b];state=op[:,164:].copy();q=op[:,:162].reshape(16,2,9,9);data=x[b*64:b*64+65]
        ins=[];zs=[];ys=[]
        for v in data[:-1]:
            u=state.copy();u[:,5:]=np.roll(state[:,5:],1,0);u[:,0]=v
            mat=q[:,0] if m<6 else q[np.arange(16),(v>=0).astype(int)]
            z=np.einsum('ijk,ik->ij',mat,u);h=z.copy()
            if m<6:
                if m!=1:h[:,0]=np.maximum(h[:,0],0) if m==2 else abs(h[:,0])
                h=np.einsum('ijk,ik->ij',q[:,1],h)
            state=h;ins.append(u);zs.append(z);ys.append(h)
        eq(log[b+1,:,164:],state)
        y=np.array(ys);pred=op[:,162]*y[:,:,0]+op[:,163]
        eq(p[b*64:b*64+64],pred)
        if m>=6:continue
        e=data[1:]-pred;g=np.zeros_like(q);delta=np.zeros_like(state)
        for t in reversed(range(64)):
            z=zs[t];mid=z.copy()
            if m!=1:mid[:,0]=np.maximum(z[:,0],0) if m==2 else abs(z[:,0])
            delta[:,0]=e[t]*op[:,162]
            g[:,1]+=delta[:,:,None]*mid[:,None,:]
            dr=np.einsum('ijk,ij->ik',q[:,1],delta)
            if m!=1:dr[z[:,0]<0,0]*=0 if m in (2,3) else -1
            g[:,0]+=dr[:,:,None]*ins[t][:,None,:]
            delta=np.einsum('ijk,ij->ik',q[:,0],dr)
            delta[:,5:]=np.roll(delta[:,5:],-1,0) if m!=4 else 0
        if m==5:g[:]=0
        H=g@q.swapaxes(-1,-2)
        omega=.1*(H-H.swapaxes(-1,-2))/np.maximum(64,2*np.linalg.norm(g,axis=(-1,-2),keepdims=True))
        new=np.linalg.solve(np.eye(9)-omega,(np.eye(9)+omega)@q)
        eq(log[b+1,:,:162],new.reshape(16,-1))
        eq(log[b+1,:,162],op[:,162]+.2*np.clip((e*y[:,:,0]).mean(0),-.5,.5))
        eq(log[b+1,:,163],op[:,163]+.2*np.clip(e.mean(0),-.5,.5))
    for idx in [0,125,len(table)-1]:
        t=a['u'][idx];b=t//64
        op=log[b];state=np.tile(op[:,164:],(8,1,1))
        q=op[:,:162].reshape(16,2,9,9)
        ledger2=np.zeros((3,4));other=np.arange(8)[:,None]^[4,2,1]
        def dist(h):return ((h[:,None]-h[other])**2).reshape(8,3,-1).sum((0,2))/32
        for time in range(b*64,t+1):
            u=state.copy();u[:,:,5:]=np.roll(state[:,:,5:],1,1);u[:,:,0]=x[time]
            if time==t-d-2:u[:,[16-d,17-d,14],0]=np.array([X,Y,C]).T
            if m>=6:
                mat=q[np.arange(16)[None,:],(u[:,:,0]>=0).astype(int)]
                state=(mat@u[...,None])[...,0]
            else:
                mid=(q[:,0]@u[...,None])[...,0]
                if m!=1:mid[:,:,0]=np.maximum(mid[:,:,0],0) if m==2 else abs(mid[:,:,0])
                state=(q[:,1]@mid[...,None])[...,0]
            ledger2[:,0]+=dist(u)-dist(state)
            ledger2[:,1]+=dist(state[:,:,0])
        ledger2[:,2]=dist(state[:,:,1:]);ledger2[:,3]=dist(state[:,0,0])
        if m==0:eq(ledger[idx],ledger2)
        eq(state[:,0,0]*op[0,162]+op[0,163],a['table'][m,idx])
def verify():
    z=json.loads((BASE/'summary.json').read_text())
    for d in (4,8):
        raw=[]
        for i in range(48):
            if config(i)[2]!=d:continue
            a=load(i);o=i%2
            p=a['table'].reshape(9,1+o,2,128,8)
            u=p[:,:,1]
            mean=.8*np.where(C==1,X,Y)*a['pol'][0]
            removed=u-u@(terms@terms.T/8)
            risk=((removed-mean)**2-(u-mean)**2).mean((1,2,3))
            blocks=[0,1664] if o else [832]
            loss=np.mean([a['loss'][:,b+736:b+768,0].sum(1)/2047 for b in blocks],0)
            raw.append([risk,loss])
        result=np.array(raw).reshape(12,2,2,9).mean(1)
        s=z[f'{d}-Together']['late']
        eq(result[:,1].mean(0),s['mse'])
        for r,arr in [(s['benefit'],result[:,0]),(s['diff'],result[:,1]-result[:,1,:1])]:
            ix=np.random.default_rng(910).integers(12,size=(20000,12))
            for v,u in zip(arr.T,r):
                eq(u['values'],v);eq([u['lo'],u['hi']],np.percentile(v[ix].mean(1),[2.5,97.5]))
if __name__=='__main__':
    for i in (0,3):
        for m in range(9):inspect(i,m)
    verify()
    print('Independent forecasts, controls, updates, factorial interventions, energy accounting, loss and intervals checked')
