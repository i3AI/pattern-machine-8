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

def check(i):
    n=cfg(i)[1];gen=rng(i,220)
    x=world(i)
    for m in range(5):
        c=Network(i,m);ref=prior.Modes(i)
        shuffle=rng(i,182)
        for l in range(0,1536,512):
            a=x[l:l+513]
            T=c.base.T.copy();U=c.U[0].copy();last=c.last.copy();C=c.base.cov.copy()
            if l==1024:
                v=copy.deepcopy(c)
                other=a.copy();other[222:]*=-3
                expected=v.observe(other,[])[0]
            y,b,term,s=c.observe(a,np.arange(512),True)
            if l==1024:close(expected[:222],y[:222])
            if m==1:
                r,pk,terms,_,_=ref.step(a,np.arange(512),True)
                for one,two in [(r,b),(pk[0],y),(terms,term),(ref.base.T,c.base.T)]:
                    np.testing.assert_array_equal(one,two)
            G,s,M,trace=c.debug
            close(last,G[0]);close((G[:-1]*U).sum(2),s)
            A,H=dense(T,n)
            close(y,b+np.einsum('tsi,sni->tn',term,H))
            sh=shuffle.permutation(16)
            close(context(s,m,sh),-context(-s,m,sh))
            close(context(np.full_like(s,.1),m,sh),0.)
            for k in range(len(M[0])):
                h=(n+2*k)//4 if m!=2 else s.shape[1]-1
                z=s[:,h] if m!=3 else s[sh,h]
                z=(z-z.mean())/z.std() if np.ptp(z)>0 else np.zeros(16)
                close(context(s,m,sh)[:,k],z)
                for j in (0,1):
                    f=M[:,k,j]
                    Z=f[:8].mean(0)@f[8:].mean(0).T
                    if m==4:Z=sum(a@b.T for a,b in zip(f,f[1:]))/15
                    elif m!=1:
                        Z+=sum(z[r]*z[t]*(f[r]@f[t].T) for r in range(0,16,2) for t in range(1,16,2))/64
                    close(.75*C[k,j]+.125*(Z+Z.T),c.base.cov[k,j])
            for j in range(18,23):
                p,q=frames(i,j)
                if j<21:
                    want=[np.sum((d@v[-1])**2)/2 for d,v in [(p,A),(q,H)]]
                else:
                    want=[sum(np.sum((d[k]@v[-3+k])**2) for k in range(2))/2 for d,v in [(p,A),(q,H)]]
                close(retained(T,p,q,j>=21),want)
    print(n,'release, alignment, timing, Plain, scores, projections and signals passed',flush=True)
if __name__=='__main__':
    for i in range(36):
        for j in range(18,23):
            p,q=frames(i,j)
            close(np.vstack((p,q))@np.vstack((p,q)).T,np.eye(4))
            close(np.square(q.T@(.8*p)).sum(),1.28)
            close(.8**2+.6**2,1)
    for i in range(3):check(i)
