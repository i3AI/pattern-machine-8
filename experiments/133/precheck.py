from run import *
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
def verify(i):
    n=cfg(i)[1];s=n//4
    for j in [0,1]:
        x,c,g,side=attention(i,j);a=x.reshape(-1,s,4)
        z,w=evaluate(side,len(x),n,None);eq(w[:-1,1::4],side[1:])
        eq(z[1:]%2,side[1:])
        switches=np.r_[np.zeros((1,s),bool),side[1:]!=side[:-1]]
        eq((z>=2)[8:],np.maximum.reduce([np.roll(switches,k,0)[8:] for k in range(8)]))
        early,swap,signs=ch.design(i)
        H=np.cumprod(np.where(rng(i,800+j).random((len(x)+43,s//4 if j else 1,2))<.01,-1,1),axis=0)
        for h in range(s):
            late=h%2!=(early[h//2]^j);k=0 if late else 43
            eq(g[4*h:4*h+4],np.array([0,0,1,1])+2*late)
            one,two=H[k:k+len(x),h//4 if j else 0].T
            eq(side[:,h],(one!=two)^swap[h])
            v=a[:-1,h][np.arange(len(x)-1),side[1:,h]]
            q=a[1:,h,2:]*(v*one[1:])[:,None]*signs[h]*(1-2*j)
            assert .69<(q>0).mean()<.71
    for m in range(7):
        A=System(i,m);B=System(i,m);D=System(i,m)
        for l in (0,512,1024):
            sl=slice(l,l+512);r=A.step(x[sl],c[sl],w[sl])
            b=x[sl].copy();b[r[:,3]==0]*=-1
            other=B.step(b,c[sl],w[sl] if m==6 else -w[sl])
            eq(np.delete(r,2,1),np.delete(other,2,1))
            b=x[sl].copy()
            if l==1024:b[107:]*=-1
            fut=D.step(b,c[sl],w[sl])
            eq(r[:107],fut[:107]);eq(np.delete(r[107],2,0),np.delete(fut[107],2,0))
            eq(r[:,3,::2]+r[:,3,1::2],1.)
        for z0 in [A,B,D]:z0.close()
    A=System(i,5);ref=prev.Agent(i,0)
    for l in range(0,17408,512):
        sl=slice(l,l+512);r=A.step(x[sl],c[sl],w[sl]);b=ref.step(x[sl],c[sl],np.zeros(n))
        eq(r[:,[0,1,7,3]],b[:,:4])
    A.close()
    print(n,'generator, timing, budgets, hidden data, Legacy and future invariance passed',flush=True)
if __name__=='__main__':
    for i in range(3):verify(i)
