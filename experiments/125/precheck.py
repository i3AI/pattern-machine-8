from run import *
import copy
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-9)
def operators(T,n):
    # Dense row maps from physical coordinates to each incoming group.
    I=np.eye(n);ops=[]
    for k in (0,1):
        a=I;stack=[I]
        for sl in groups(n):
            a=np.einsum('bsi,sji->bsj',a.reshape(n,-1,4),T[sl,k]).reshape(n,-1)
            stack.append(a)
        ops.append(stack)
    return ops


def dense(T,n):
    A,H=operators(T,n)
    return [np.concatenate(a,axis=1).reshape(n,-1,4).transpose(1,0,2) for a in (A,H)]

def fixture():
    assert hashlib.sha256((BASE/'source.npz').read_bytes()).hexdigest()=='562ae6dbacae7b5f228e7ad35f59a04869c6567047d4ff85f960d0ad04b9dadd'
    with np.load(BASE/'source.npz') as f:
        for k in range(12):
            raw,d=mixed(3*k+2)
            assert raw.min()==-1 and raw.max()==1
            for i in (3*k,3*k+1):
                a,g=mixed(i);close(a,raw[:,:a.shape[1]]);close(g,d[:len(g)])
            for tp,key in enumerate(('prose','code','ink')):
                z=raw.reshape(8192,-1,4)[:,d==tp].transpose(1,0,2).reshape(-1,32768)
                if tp<2:close(np.packbits(z>0,axis=1),f[key][k])
                else:
                    for h in range(8):
                        p=np.random.default_rng([125,k,100+h]).permutation(4)
                        close((z[2*h:2*h+2]+1)*127.5,f[key][k,2*h+(p[p>=2]-2)])
    print('source hashes, normalized groups, inverse packing and nested widths verified',flush=True)
def check(i):
    n=cfg(i)[1];s=n//2-1
    x,_=world(i);order,sh=schedule(i)
    for sl in groups(n):
        assert np.all(np.sort(order[:,sl],axis=1)==np.arange(sl.start,sl.stop))
        assert np.all(np.sort(sh[:,sl],axis=1)==np.arange(sl.start,sl.stop))
    close(np.take_along_axis(order,order,axis=1),np.tile(np.arange(s),(len(order),1)))
    assert (order[:,:-1]!=np.arange(s-1)).all()
    for j in (1,3,5):
        p,q=frames(i,j);close(np.vstack((p,q))@np.vstack((p,q)).T,np.eye(4))
    y123=prior.Modes(i)
    for m in range(7):
        a=Network(i,m,order,sh);a.base.capture=True
        for u in range(2):
            l=512*u
            raw=x[l:l+513]
            if u==1:
                other=copy.deepcopy(a);v=raw.copy();v[165:]*=-2
                prefix=other.observe(v,[])[0][:165]
            T=a.base.T.copy();W=a.base.W[:-4].reshape(s,4,9).copy()
            last=a.base.last.copy()
            b=copy.deepcopy(a)
            y,add,bottom=a.observe(raw,np.arange(512))
            if u==1:close(prefix,y[:165])
            A,H=dense(T,n)
            close(y,np.einsum('tsi,sni->tn',add,H))
            close(bottom,add[:,:n//4].reshape(512,n))
            if m==1:
                _,pk,_,_,_=y123.step(raw,[],True)
                for v,w in [(pk[0],y),(y123.base.W,a.base.W),(y123.base.T,a.base.T)]:
                    np.testing.assert_array_equal(v,w)
            _,_,_,_,_,_,_,tr,_=b.base.step(raw,[],True)
            X=tr[:,3];Y=tr[:,1].reshape(512,s,4)
            h=np.concatenate((X.reshape(512,s,4),np.vstack((last,X[:-1])).reshape(512,s,4),np.ones((512,s,1))),2)
            close(X.reshape(512,s,4),np.einsum('tn,sni->tsi',raw[:-1],A))
            for j in range(16):
                sl=slice(32*j,32*(j+1));idx=16*u+j
                close(a.base.log[j],W)
                offer=W[order[idx]].copy()
                if m==3:
                    for g in groups(n):offer[g]=W[g].mean(0)
                if m==4:offer[:,:,:8]=W[:,:,:8]
                d=offer-W
                f=np.einsum('sij,tsj->tsi',W,h[sl]);e=Y[sl]-f
                close(f,tr[sl,0].reshape(32,s,4))
                v=np.einsum('sij,tsj->tsi',d,h[sl])
                co=(v*e).sum((0,2));en=(v*v).sum((0,2))
                t=np.clip(co/np.where(en>0,en,1.),0,.5)
                close(a.base.trial[j],np.stack([co,en],1))
                err=((e-v*t[:,None])**2).sum((0,2))
                for k in (0,.125,.25,.375,.5):assert (err<=((e-v*k)**2).sum((0,2))+1e-9).all()
                if m==1:t[:]=0
                if m==2:t[:-1]=.25
                if m==3:t[:-1]=.5
                if m==5:t=t[sh[idx]]
                if m==6:t[n//4:]=0
                close(t,a.base.accept[j])
                W+=.12*np.clip(np.einsum('tsi,tsj->sij',e,h[sl])/32,-1,1)+t[:,None,None]*d
            close(W,a.base.W[:-4].reshape(s,4,9))
    print(n,'matching, clock, gradients, candidates, updates, Private and decomposition passed',flush=True)
if __name__=='__main__':
    fixture()
    for i in range(3):check(i)
