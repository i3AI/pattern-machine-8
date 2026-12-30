from run import *
def same(x,y,tol=2e-8):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0)
def independent(m,w,inp,result,blocks):
    # Separate array implementation of the learning step. Reconstruct forward state
    # from time zero. Check selected complete reverse blocks and their successors.
    x,_,lag,_=inp
    loss,ss,ef,ex,p=result
    n=2 if m==5 else w+1
    l=w if m==5 else 1
    q=p[...,:-2].reshape(NB,16,l,2,n,n)
    a=p[..., -2];bias=p[:, :,0,-1]
    if m!=4:same(np.swapaxes(q,-1,-2)@q-np.eye(n),0.)
    else:same(np.linalg.norm(q,axis=-1),1.)
    same(a[0],.1);same(bias[0],0)
    h=np.zeros((16,l,n-1));cols=np.arange(16)
    def map_at(b,z):
        idx=(z>=0).astype(int) if m!=1 else np.zeros(len(z),int)
        return q[b,cols,:,idx]
    def forward(mat,u):
        v=(mat@u[...,None])[...,0]
        scale=np.ones(v.shape[:2])
        if m==4:
            scale=1/np.maximum(1.,np.linalg.norm(v[:,:,1:],axis=2)/(3*np.sqrt(w)))
            v[:,:,1:]*=scale[:,:,None]
        return v,scale
    for b in range(max(blocks)+1):
        base=B*b; timeline=np.arange(base,base+B)
        gates=(x[timeline]>=0).astype(int)*(m!=1)
        mat=q[b,cols[None,:],:,gates]
        tin=np.empty((B,16,l,n));v=np.empty_like(tin);guard=np.empty((B,16,l))
        for j in range(B):
            tin[j,:,:,0]=x[base+j,:,None]
            tin[j,:,:,1:]=h
            v[j],guard[j]=forward(mat[j],tin[j])
            h=np.roll(v[j,:,:,1:],1,axis=0)
        if b not in blocks:continue
        pred=bias[b]+(a[b]*v[...,0]).sum(-1)/np.sqrt(l)
        same(pred[:,[0,6,5]],ex[timeline,:,0])
        diff=x[timeline+1]-pred
        same(np.sum(diff[lag[timeline]!=-2]**2,axis=0),loss[b],1e-6)
        same((guard<1).sum((0,2)),ss[b,:,3])
        same((a[b]**2).mean(-1),ss[b,:,0])
        same(bias[b],ss[b,:,1])
        if b+1<NB:
            da=(v[...,0]*diff[...,None]).mean(0)/np.sqrt(l)
            same(a[b+1],a[b]+.2*np.clip(da,-.5,.5))
            same(bias[b+1],bias[b]+.2*np.clip(diff.mean(0),-.5,.5))
            e=np.zeros_like(v)
            e[...,0]=a[b]*diff[...,None]/np.sqrt(l)
            if m!=3:
                for j in range(B-1,0,-1):
                    if m==4:
                        raw=v[j,:,:,1:]
                        proj=(raw*e[j,:,:,1:]).sum(-1,keepdims=True)/(9*w)
                        e[j,:,:,1:]=np.where((guard[j]<1)[...,None],guard[j,...,None]*(e[j,:,:,1:]-proj*raw),e[j,:,:,1:])
                    r=np.einsum('ijkl,ijk->ijl',mat[j],e[j])
                    e[j-1,:,:,1:]=np.roll(r[:,:,1:],-1,axis=0)
                if m==4:
                    raw=v[0,:,:,1:]
                    proj=(raw*e[0,:,:,1:]).sum(-1,keepdims=True)/(9*w)
                    e[0,:,:,1:]=np.where((guard[0]<1)[...,None],guard[0,...,None]*(e[0,:,:,1:]-proj*raw),e[0,:,:,1:])
            for key in range(1 if m==1 else 2):
                Q=q[b,:,:,key]
                g=np.einsum('tijk,tijl,ti->ijkl',e,tin,gates==key)/B
                g/=np.maximum(1.,2*np.linalg.norm(g,axis=(2,3),keepdims=True))
                if m==2:want=Q
                elif m==4:
                    raw=Q+.2*g;want=raw/np.linalg.norm(raw,axis=3,keepdims=True)
                else:
                    tmp=g@np.swapaxes(Q,-1,-2);s=.1*(tmp-np.swapaxes(tmp,-1,-2))
                    want=np.linalg.solve(np.eye(n)-s,(np.eye(n)+s)@Q)
                same(want,q[b+1,:,:,key])
        if lag[base]<0:continue
        # Replace one observation, recompute all sites from its tick to the endpoint.
        if m==0:
            check=np.zeros((3,5))
            for j in range(8,B):
                if lag[base+j]<0:continue
                for row,d in enumerate([lag[base+j],15-lag[base+j],2]):
                    d=int(d);end=6 if row==2 else 0
                    source=(end-d)%16
                    u=tin[j-d].copy()
                    for r in range(j-d,j+1):
                        obs=x[base+r].copy()
                        if r==j-d:obs[source]*=-1
                        u[:,:,0]=obs[:,None]
                        if r==j:check[row,1]+=((u[end,:,1:]-tin[j,end,:,1:])**2).sum()
                        trial,_=forward(map_at(b,obs),u)
                        if r==j-d:check[row,0]+=((trial[source,:,1:]-v[r,source,:,1:])**2).sum()
                        u[:,:,1:]=np.roll(trial[:,:,1:],1,axis=0)
                    check[row,2]+=((trial[end,:,0]-v[j,end,:,0])**2).sum()
                    pred2=bias[b,end]+np.dot(a[b,end],trial[end,:,0])
                    check[row,3]+=(pred2-pred[j,end])**2
                    check[row,4]+=(x[base+j+1,end]-pred2)**2-diff[j,end]**2
            same(check,ef[b,:,:5],1e-6)
def audit(i):
    k,o,w=config(i);z=load(i);inp=world(k,o)
    x,ref,lag,pol=inp
    t=z['t']
    assert all(np.isfinite(v).all() for v in z.values())
    for name,v in dict(obs=x[t],y=x[t+1],ref=ref[t],polarity=pol,sel=lag[t]).items():same(z[name],v)
    assert (lag==-2).sum()==6 and len(t)==42
    for j in range(3):
        s=j*12288;idx=np.arange(s+8,s+8191)
        far=np.where((x[idx-4,12]>0)==(j!=1),x[idx-8,8],x[idx-7,9])
        same(ref[idx,0],far);same(ref[idx,6],x[idx-2,4])
        r=np.random.default_rng([89600+k,j])
        raw=r.choice([-1.,1.],(8200,16))
        taps=r.random((8192,2))[8:-1]
        same(x[idx+1][:,[0,6]],ref[idx][:,[0,6]]*np.where(taps<.1,-pol,pol))
        same(raw[16:-1,1:6],x[idx,1:6])
        with np.load(SOURCE) as src:
            st=(j//2)*65536
            v=x[s+8192:s+12288].ravel()
            if (o+j)%2:same((v+1)*127.5,src['ink'][k].ravel()[st:st+65536])
            else:same(np.packbits(v>0),src['text'][k,st//8:(st+65536)//8])
    allx=[]
    for m in range(8):
        r=compute(k,w,m,inp,i in (0,2))
        allx.append(r[3])
        for key,a in zip(('loss','stat','eff'),r):
            if key!='eff' or m<6:same(z[key][m],a.astype('f'),0)
        same(z['examples'][m],r[3][t].astype('f'),0)
        if i in (0,2) and m<6:
            independent(m,w,inp,r,[0,21,127,138,192,383,510,575] if m==0 else [0,55,131,192])
            x2=x.copy();x2[175:]*=-1
            same(compute(k,w,m,(x2,ref,lag,pol),False,3)[3][:175],r[3][:175],0)
    same(samples(np.stack(allx),x),t,0)
    for j,m in enumerate((0,6)):same(compute(k,w,m,world(k,o,True))[0].astype('f'),z['null'][j],0)
    print('verified',i,flush=True)
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==48
    for i in (map(int,sys.argv[1:]) if sys.argv[1:] else range(48)):audit(i)
