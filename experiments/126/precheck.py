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
    assert hashlib.sha256((REF/'source.npz').read_bytes()).hexdigest()=='562ae6dbacae7b5f228e7ad35f59a04869c6567047d4ff85f960d0ad04b9dadd'
    with np.load(REF/'source.npz') as f:
        import stream125
        for k in range(12):
            raw,d=mixed(3*k+2)
            assert raw.min()==-1 and raw.max()==1
            for i in (3*k,3*k+1,3*k+2):
                a,g=mixed(i);close(a,raw[:,:a.shape[1]]);close(g,d[:,:g.shape[1]])
                v,orig=stream125.mixed(i);v=v.reshape(4,2048,-1,4)
                for pack in range(g.shape[1]//4):
                    order=np.random.default_rng([126,k,pack]).permutation(4)
                    for j in range(4):
                        for l in range(4):
                            h=4*pack+l;r=4*pack+order[(l-j)%4]
                            close(g[j,h],orig[r]);close(a[2048*j:2048*(j+1),h*4:h*4+4],v[j,:,r])
    print('source hashes, normalized groups, relocations and nested widths verified',flush=True)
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
    slots=np.arange(2*s).reshape(2,s)
    for pair in order[:16]:
        a,b=slots;swap=np.arange(s)%2==1
        slots=np.stack([np.where(swap,b,a),np.where(swap,a,b)[pair]])
        assert sorted(slots.ravel())==list(range(2*s))
    y123=prior.Modes(i)
    for m in range(7):
        a=Network(i,m,order,sh);a.base.capture=True
        V=np.zeros((s,4,9));H0=V.copy()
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
                close(a.base.log[j],[W,V])
                def result(w):
                    return Y[sl]-np.einsum('sij,tsj->tsi',w,h[sl])
                def update(w,e):
                    return w+.12*np.clip(np.einsum('tsi,tsj->sij',e,h[sl])/32,-1,1)
                e=result(W);v=result(V)
                close(Y[sl]-e,tr[sl,0].reshape(32,s,4))
                loss=np.stack([(e*e).sum((0,2)),(v*v).sum((0,2))],1)
                close(loss,a.base.trial[j]);close((result(H0)**2).sum((0,2)),a.base.alt[j])
                take=loss[:,1]<loss[:,0]
                if m in (1,4):take[:]=False
                if m==5:take=take[sh[idx]]
                close(take,a.base.accept[j])
                mask=take[:,None,None];rest=np.where(mask,W,V)
                H0=update(W,e);W=np.where(mask,update(V,v),H0)
                V=rest[order[idx]]
                if m==2:V=rest
                if m==6:V[n//4:]=rest[n//4:]
                if m==3:V[:-1]=W[order[idx,:-1]]
                if m==4:
                    for group in groups(n):W[group]=W[group].mean(0)
            close(V,a.base.spare.reshape(s,4,9))
            close(W,a.base.W[:-4].reshape(s,4,9))
    print(n,'matching, clock, gradients, candidates, updates, Private and decomposition passed',flush=True)
if __name__=='__main__':
    fixture()
    for i in range(3):check(i)
