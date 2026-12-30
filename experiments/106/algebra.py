"""No learned trials. Check local requests, update direction and impulse storage."""
import numpy as np

def matrices(angles):
    c,s=np.cos(angles),np.sin(angles)
    return np.stack([c,s,s,-c],-1).reshape(-1,2,2)

def go(angles,x,initial):
    mats=matrices(angles)
    states=initial.copy()
    frames=[]
    out=[]
    for u in x:
        line=[]
        for j,q in enumerate(mats):
            a=np.array([u,states[j]])
            y=q@a
            line.append((a,y))
            u,states[j]=y
        frames.append(line)
        out.append(u)
    return np.array(out),states,frames

def test():
    rng=np.random.default_rng(106)
    for angles in [np.arccos([-.75,.2,.65]),np.full(3,np.pi/2),np.arccos([.88,-.48,.11])]:
        q=matrices(angles)
        a=np.zeros(2048);a[0]=1
        out,state,_=go(angles,a,np.zeros(3))
        close=np.testing.assert_allclose
        close([out@out,np.arange(len(out))@(out**2)],[1,3],atol=1e-12,rtol=1e-12)
        x,initial,p,s=[rng.normal(size=m) for m in (64,3,64,3)]
        y,last,frames=go(angles,x,initial)
        close(y@y+last@last,x@x+initial@initial,rtol=1e-13)
        g=np.zeros_like(angles)
        G=np.zeros_like(q)
        dv=s.copy()
        dx=np.zeros_like(p)
        for t in reversed(range(len(x))):
            r=p[t]
            for j in reversed(range(len(q))):
                u,z=frames[t][j]
                g[j]+=dv[j]*z[0]-r*z[1]
                G[j]+=np.outer([r,dv[j]],u)
                r,dv[j]=q[j]@[r,dv[j]]
            dx[t]=r
        skew=G@q.transpose(0,2,1)-q@G.transpose(0,2,1)
        close(skew[:,1,0],g,atol=1e-12)
        scale=.2/np.maximum(64,2*np.linalg.norm(G,axis=(1,2)))
        I=np.eye(2)
        L=skew*scale[:,None,None]/2
        step=np.linalg.solve(I-L,(I+L)@q)
        close(step,matrices(angles+2*np.arctan(scale*g/2)),atol=1e-12)
        def score(params):
            y,v,_=go(params[:3],params[3:-3],params[-3:])
            return y@p+v@s
        z=np.r_[angles,x,initial]
        eps=1e-6
        diff=[(score(z+eps*b)-score(z-eps*b))/(2*eps) for b in np.eye(len(z))]
        close(diff,np.r_[g,dx,dv],atol=2e-8,rtol=2e-8)
    print('Checked impulse energy and first moments, 210 derivatives and three Cayley steps')

if __name__=='__main__':test()
