"""Independent checks of physical trajectories, causal timing and selected fits."""
from score import *

def eq(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-10,atol=2e-10)

def ring(x,radius=1):
    n=x.shape[-1]
    return x[..., (np.arange(n)[:,None]+np.arange(-radius,radius+1))%n]

def simulate_check(r,n,d,a):
    m=r['modes'];e=r['edges'];x=r['x']
    assert np.array_equal(np.sort(r['perm']),np.broadcast_to(np.arange(4),(n,4)))
    assert e[0]==0 and e[-1]==2176
    assert (abs(e-np.cumsum([0,256,256,256]+[96]*6+[256]+[96]*6))<=15).all()
    assert (m[1:]!=m[:-1]).all() and (m[:9]<3).all() and (m>=0).all() and (m<=3).all()
    assert (m[[0,1,2,9]]==np.arange(4)[:,None]).all()
    if not a:assert (m==m[:,:1]).all()
    eq(x[0],r['init'])
    mode=m[np.digitize(np.arange(2176),e[1:])]
    k=np.take_along_axis(r['perm'].T,mode,axis=0)
    w=np.array([[1,0,0],[0,0,1],[-1,0,0],[0,0,-1]],float)[k]
    other=np.einsum('tnf,tnf->tn',ring(x[:-1]),w)
    u=r['noise']
    if d:
        assert np.all(abs(x)==1)
        eq(x[1:],np.select([u>=.93,u>=.86,u>=.70],[1.,-1.,x[:-1]],other))
    else:eq(x[1:],u+.18*x[:-1]+.72*other)
    w*=.70 if d else .72
    w[:,:,1]=.16 if d else .18
    return w,mode

def verify_maps(r,h):
    x=r['x'];n=x.shape[-1]
    bank,pick,latest=[r[k] for k in (['bank','pick','recent'] if h==1 else ['direct','dpick','fallback'])]
    f=ring(x[:-h],h)
    y=x[h:]
    width=f.shape[-1]
    z=np.concatenate([f,y[...,None]],2)
    moments=np.einsum('tni,tnj->tnij',z,z)
    prefix=np.zeros((len(z)+1,n,width+1,width+1))
    np.cumsum(moments,axis=0,out=prefix[1:])
    def verify(left,right,w):
        g=prefix[right]-prefix[left]
        eq((g[...,:width,:width]@w[...,None])[...,0]+w,g[...,:width,width])
    ends=np.maximum(0,np.arange(0,2176,4)+1-h)
    verify(np.maximum(ends-64,0),ends,latest)
    if h==1:verify(np.maximum(ends-12,0),ends,r['fast'])
    origins=64*np.arange(len(bank))
    verify(origins,origins+64,bank)
    assert len(bank)==(ends[-1]-12)//64
    weights=np.empty((*pick.shape,width))
    mean=latest.copy()
    for j,b in enumerate(ends):
        ids=np.flatnonzero(origins+64+h-1<=4*j-12)[-24:]
        q=pick[j]
        if not len(ids):
            assert (q==-1).all()
            weights[j]=latest[j]
            continue
        assert np.isin(q,ids).all()
        cand=bank[ids]
        loss=np.square((f[b-12:b,None]*cand).sum(-1)-y[b-12:b,None]).sum(0)
        metrics=[loss]
        if h==1:
            mean[j]=cand.mean(0)
            metrics+=[np.repeat(loss.sum(1,keepdims=True),n,axis=1),ring(loss).sum(-1)]
            assert (q[1]==q[1,0]).all()
        for i,g in enumerate(metrics):
            eq(g[q[i]-ids[0],np.arange(n)],g.min(0))
            weights[j,i]=bank[q[i],np.arange(n)]
    return weights,mean

def check(s,n,d,a):
    r=read(s,n,d,a)
    w,mode=simulate_check(r,n,d,a)
    w1,av=verify_maps(r,1)
    w2,_=verify_maps(r,2)
    p=play(r,d)
    assert np.array_equal(r['digest'],digest(p))
    x=r['x'][:-2]
    idx=np.arange(2175)//4
    for j,w0 in enumerate([w1[:,0],w1[:,1],w1[:,2],r['recent'],r['fast'],av,w1[:,0],w1[:,0],w,None]):
        if j==9:
            eq(p[:,j],0)
            continue
        f=w0[:-1] if j==8 else w0[idx]
        first=np.einsum('tij,tij->ti',ring(x),f)
        eq(p[0,j],first)
        u=ring(first)
        if j==6:u[:,:,[0,2]]=ring(p[0,3])[:,:,[0,2]]
        if j==7:f=w2[idx,0];u=ring(x,2)
        eq(p[1,j],np.einsum('tij,tij->ti',u,f))
    doc=json.loads(file(s,n,d,a).read_text())
    losses=np.square(p-np.stack([r['x'][1:-1],r['x'][2:]])[:,None])
    ms={k:np.zeros((2175,n),bool) for k in doc['scores']}
    ms['Life'][:]=True
    ms['D'][r['edges'][9]:r['edges'][10]]=True
    ms['Learned'][r['edges'][10]-64:r['edges'][10]]=True
    hist=set()
    trace=np.zeros((8,12));counts=np.zeros(8)
    for j,(lo,hi) in enumerate(zip(r['edges'],r['edges'][1:])):
        new=[]
        for i,c in enumerate(ring(r['modes'][j])):
            k=(i,*c)
            new.append(k not in hist)
            hist.add(k)
        if j<3 or j==9:continue
        ms['First'][lo]=True
        ms['Early'][lo:lo+32]=True
        ms['Before' if j<9 else 'After'][lo:lo+32]=True
        ms['Late'][hi-32:hi]=True
        if a:ms['New'][lo:lo+32]=new
        for t in range(lo,lo+32):
            g=(t-lo)//4
            sel=np.flatnonzero(new) if a else np.arange(n)
            scores=losses[1,:,t][:,sel]
            stamps=r['pick'][t//4,0]
            peers=ring(stamps)[sel]
            split=(peers[:,0]!=peers[:,1])|(peers[:,1]!=peers[:,2])
            start=stamps*64
            match=(mode[start[:,None]+np.arange(64),np.arange(n)[:,None]]==mode[t,:,None]).all(1)
            trace[g]+=np.r_[scores.sum(1),split.sum(),ring(match)[sel].all(1).sum()]
            counts[g]+=len(sel)
    eq(trace/counts[:,None],np.load(BASE/'traces'/file(s,n,d,a).with_suffix('.npy').name))
    for k,mask in ms.items():
        v=doc['scores'][k]
        assert mask.sum()==v['count']>0
        eq(np.einsum('hmti,ti->hm',losses,mask)/mask.sum(),v['mse'])
    for eg in doc['examples']:
        t,i=eg['t'],eg['i']
        assert ms['New' if a else 'Early'][t,i]
        eq(eg['x'],ring(x[t],2)[i])
        eq(eg['pred'],p[:,:,t,i]);eq(eg['truth'],r['x'][t+1:t+3,i])
        eq(eg['peers'],ring(p[0,:,t])[:,i])
        eq(eg['modes'],ring(mode[t])[i]);eq(eg['choice'],ring(r['pick'][t//4])[:,i])
        eq(eg['direct'],r['dpick'][t//4,0,i])
        eq(eg['weights'],w1[t//4,0,np.arange(i-1,i+2)%n])
    print(s,n,d,a,flush=True)
if __name__=='__main__':check(*job(int(sys.argv[1])))
