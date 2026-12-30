"""Post-scoring analysis of available source and response signals."""
from score import *
def direction(theta):
    n=theta.shape[-1]+2
    v=np.ones(theta.shape[:-1]+(2,))
    for sl in reversed(list(layers(n))):
        a=theta[...,sl]
        v=np.stack([v*np.cos(a),v*np.sin(a)],-1).reshape(*v.shape[:-1],-1)
    return v.reshape(*theta.shape[:-1],2,n//2)
def check(i):
    k,n=cfg(i);P,Q=frames(i);a=load(i);x=world(i)[0];t=cut(i);out={}
    for j in (0,2,8,9):
        end=t[j+1];M=a['maps'][:,end//512-16:end//512]
        u=direction(M[:,:,:-2,3]);v=direction(M[:,:,:-2,4])
        close=lambda a,b:np.testing.assert_allclose(a,b,atol=1e-11)
        close(u[:,-1].reshape(8,-1),basis(M[:,-1,:-2,3])[:,-2:].sum(1))
        close(v[:,-1].reshape(8,-1),basis(M[:,-1,:-2,4])[:,-2:].sum(1))
        d=delayed(i,j);target=1-d
        def alignment(pair,side,row):
            return ((pair[:,:,side]@row[side*n//2:(side+1)*n//2])**2).mean(1)
        q=x[end-8192:end]@Q[target]
        beta=.56*sign(i,j) if j in (8,9) else 0.
        out[VISITS[j]]=dict(source=alignment(u,d,P[d]),target=alignment(v,target,Q[target]),
            local=alignment(u,target,Q[target]),direct=alignment(u,target,P[target]),
            own=np.array([((q[1:]-beta*q[:-1])**2).mean()]))
    return out
if __name__=='__main__':
    out={}
    for j,n in enumerate((8,32,128)):
        z=[check(i) for i in range(j,36,3)]
        out[n]={w:{key:[stat(a) for a in np.stack([r[w][key] for r in z]).T] for key in row} for w,row in z[0].items()}
        for w in out[n]:
            print(n,w,[(key,round(v[0]['mean'],5)) for key,v in out[n][w].items()])
    (BASE/'overlap.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
