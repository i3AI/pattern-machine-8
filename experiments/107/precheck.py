from run import *
from numpy.testing import assert_allclose as close
def wire(pair,layout,turn):
    n=len(pair[0]);parts=[];edges=[]
    donor=lambda i: int((i%16 in range(2,6)) or (i%16 in range(8,[14,16][layout])))
    for i in range(n):
        parts.append(pair[donor(i)][i])
        r=donor(i)-donor(i+1)
        edges.append(turn[i] if r>0 else turn[i].T if r<0 else np.eye(4))
    return np.array(parts),np.array(edges)
def simulate_direct(state,edges,x,h=None):
    if h is None:h=state[:,164:]
    q=unpack(state)
    out=[];rec=[]
    for val in x:
        prev=np.einsum('nij,nj->ni',edges,h[:,5:])
        u=np.column_stack([val,h[:,1:5],np.roll(prev,1,0)])
        z=(q[:,0]@u[...,None])[...,0];z[:,0]=abs(z[:,0])
        h=(q[:,1]@z[...,None])[...,0]
        rec.append(h);out.append(h[:,0]*state[:,162]+state[:,163])
    return np.array(out),np.array(rec)
def check_probe(i,j):
    k,n=cfg(i);d=[4,8,4][j]
    for code in (62,63):
        x,pi=probe(i,j,code)
        for r in range(n//16):
            e=r*16+16
            rng=np.random.default_rng([98000+k,r,j,code])
            u=rng.choice([-1.,1.],size=(2069,16))
            noise=np.where(rng.random((2049,2))<.1,-1,1)
            t=np.arange(2048)+20
            far=u[t-d-2,16-d+(u[t-d-2,14]<0)]
            ref=np.stack([far,u[t-2,4]],1)*noise[:-1]*pi[r]
            np.testing.assert_array_equal(x[1:,[e%n,e-10]],ref)
def checks(i):
    n=cfg(i)[1];J=[];snaps=[]
    for donor in (0,1):
        x,state=world(i,donor)
        x=x[:769].copy();f=schedule(i,donor,768)[1]
        p,s,j=train(x,state,f,np.array([640]))
        x[640:]*=-1.
        pp,ss,jj=train(x,state,f,np.array([640]))
        for a,b in [(s,ss),(p[:640],pp[:640]),(j,jj)]:np.testing.assert_array_equal(a,b)
        J.append(descriptor(j[0]));snaps.append(s[0])
    mat,_=align(i,0,snaps,np.array(J))
    for layout in (0,1):
        for d in (4,8):
            x,_=probe(i,int(d==8),63)
            turn=mat[1]
            state,edge=wire(snaps,layout,turn)
            new=splice(snaps,layout,turn)
            p,h=roll(new,x[:-1])
            px,hx=simulate_direct(state,edge,x[:96])
            close(px,p[:96],atol=1e-12);close(hx,h[:96],atol=1e-12)
            slopes=action(new,h,x,d)
            for k in (0,1,5):
                b=POS[k];t=b-d-2
                y=np.zeros((d+3,n));y[0]=x[t]
                y[0,16-d::16]=y[0,17-d::16]=0.
                for j in (0,1):
                    def act(v):
                        y[0,16-d+j::16]=v
                        return simulate_direct(state,edge,y,h[t-1])[0][-1,::16]
                    grad=(act(1.e-6)-act(-1.e-6))/2.e-6;act(0)
                    close(slopes[k,:,j],np.roll(grad,-1),atol=2e-9)
if __name__=='__main__':
    for i in range(24):
        for j in range(3):check_probe(i,j)
    for i in (0,1):checks(i)
    print('Verified all test labels and sampled chronology, separate wire transforms and action slopes')
