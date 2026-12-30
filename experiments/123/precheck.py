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
def intervention(i,T,U,g):
    n=cfg(i)[1];p,q=directions(i);a,h=dense(T,n)
    # Add/subtract a unit previous change of relation 0, read out source 1.
    delta=(h.transpose(0,2,1)@q[0])[:,:,None]*(p[0]@a)[:,None,:]
    def forecast(G):
        y=[]
        for m in (0,1,2,0,3):
            u=U[m].reshape(-1,4,4)
            w=G if m==1 else u*(u*G).sum((1,2))[:,None,None]
            term=(h@w@a.transpose(0,2,1)@p[1])*g[m,:,None]
            y.append(q[1]@(term[-1] if len(y)==3 else term.sum(0)))
        return np.array(y)
    z=rng(i,183).normal(size=delta.shape)
    close((forecast(z+delta)-forecast(z-delta))/2,effect(T,U,g,p,q))

def check(i):
    n=cfg(i)[1];p,q=directions(i);s=n//2-1
    close(np.vstack((p,q))@np.vstack((p,q)).T,np.eye(4))
    close(2*.45**2,.405)
    c=Modes(i);base=old.Cascade(i)
    gen=rng(i,197)
    for frame in range(3):
        x=gen.normal(size=(513,n));T=c.base.T;U=c.U.copy();g=c.gain()
        a,h=dense(T,n);alt=copy.deepcopy(c)
        y,pk,terms,iso,(G,tr,stats)=c.step(x,np.arange(512),True)
        close(y,base.step(x,[])[0][0])
        changed=x.copy();changed[187:]*=-2
        close(pk[:,:187],alt.step(changed,[])[1][:,:187])
        e=x[1:]-y
        r=h.transpose(0,2,1)@e.T
        obs=x[:-1]@a
        close(obs.transpose(1,0,2).reshape(512,-1),tr[:,3])
        rec=(r.reshape(s,4,16,32).transpose(2,0,1,3)@obs.reshape(s,16,32,4).transpose(1,0,2,3))/32
        close(rec.reshape(16,s,16),G[1:])
        for m in range(4):
            u=U[m]
            w=G[:-1] if m==1 else (G[:-1]*u).sum(2,keepdims=True)*u
            ff=(obs.reshape(s,16,32,4)@w.reshape(16,s,4,4).transpose(1,0,3,2)).reshape(s,512,4)
            close((ff*r.transpose(0,2,1)).sum((1,2)),stats[m,:,0])
            close((ff*ff).sum((1,2)),stats[m,:,1])
            correction=ff*g[m,:,None,None]
            yy=correction@h.transpose(0,2,1)
            close(pk[m],y+yy.sum(0))
            if m==0:
                close(pk[4],y+yy[-1])
                close(terms,correction.transpose(1,0,2))
                close(iso.sum(0),(2*yy*e-yy**2).sum((1,2)))
        intervention(i,T,U,g)
    assert np.any(g)
    print(n,'Base, timing, projected gradients, proposals, charges and intervention verified')
if __name__=='__main__':
    for i in range(36):
        p,q=directions(i)
        close(np.vstack((p,q))@np.vstack((p,q)).T,np.eye(4))
        for j in (15,16,17):
            z=signs(i,j)
            assert np.all(abs(z)==1) and (j==16 or np.all(z[:,0]*z[:,1]==16-j))
    for i in range(3):check(i)
