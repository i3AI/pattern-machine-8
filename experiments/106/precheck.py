from run import *
from importlib.util import spec_from_file_location,module_from_spec
s=spec_from_file_location('old105',BASE.parent/'105'/'run.py')
old=module_from_spec(s);s.loader.exec_module(old)
close=np.testing.assert_allclose
def forward(m,snap,inputs,restore=None):
    n=inputs.shape[1]
    states=snap[:n*173].reshape(n,173)
    params=states[:,:162].reshape(n,2,9,9)
    aux=snap[n*173:].reshape(n,36)
    c,v=np.moveaxis(aux[:,:24].reshape(n,12,2) if restore is None else restore,-1,0)
    mem=aux[:,24:].copy()
    h=states[:,164:].copy()
    widths=[0,1,3,8] if m==3 else [3]*4
    for readings in inputs:
        h[:,0]=readings;h[:,5:]=np.roll(h[:,5:],1,axis=0)
        z=np.einsum('nij,nj->ni',params[:,0],h)
        if m!=7:z[:,0]=abs(z[:,0])
        h=np.einsum('nij,nj->ni',params[:,1],z)
        if m not in [4,6,7]:
            j=0
            for a,d in enumerate(widths):
                for _ in range(d):
                    u=h[:,a+1].copy();r=mem[:,j].copy()
                    h[:,a+1]=u*c[:,j]+r*v[:,j];mem[:,j]=u*v[:,j]-r*c[:,j]
                    j+=1
    return h[:,0]*states[:,162]+states[:,163],h,mem
def compare(i):
    k,n=cfg(i)
    x,start=world(i);sp,label,tt=queries(i,x)
    _,_,fire=schedule(i,192);f=fire[0].copy()
    x=x[:193].copy()
    times=np.arange(193,dtype='i')
    sp=sp[sp[:,0]<192].copy();sp[:,4]=tt[sp[:,4]]
    for m in range(8):
        initial=angles(i,m)
        p,S=train(m,x,start,initial,f,times)
        if m in (4,6,7):
            p0,s0=old.train({4:0,6:3,7:4}[m],x,start,f,times)
            np.testing.assert_array_equal(p,p0)
            close(S[:,:173*n].reshape(-1,n,173),s0,atol=2e-13)
        z=x.copy();z[64:]*=-1
        _,altered=train(m,z,start,initial,f,times)
        np.testing.assert_array_equal(S[:65],altered[:65])
        for t in (0,2,31,63,64,92,127,128,180):
            a,h,mem=forward(m,S[t],x[t:t+1])
            # At a boundary only, the pre-observation maps can change before live use.
            ok=~f[t-1].astype(bool) if m<5 else np.full(n,t%64!=0)
            if not t:ok[:]=True
            close(a[ok],p[t,ok],atol=1e-13)
            close(h[ok],S[t+1,:173*n].reshape(n,173)[ok,164:],atol=1e-13)
            close(mem[ok],S[t+1,173*n:].reshape(n,36)[ok,24:],atol=1e-13)
        out=probe(n,m,x,initial,sp,S)
        for idx in list(range(n//16))+list(range(len(sp)-n//16,len(sp))):
            b,r,d,w,a=sp[idx]
            e=16*r+16
            for j in range(16 if m in [0,5] else 8):
                z=x[a:b+1].copy()
                z[b-a-d-2,e-d:e-d+2]=[1 if j&4 else -1,1 if j&2 else -1]
                z[b-a-w-2,e-2]=1 if j&1 else -1
                y=forward(m,S[a],z,initial if j>=8 else None)[0][e%n]
                close(y,out[idx,j],atol=2e-13,rtol=1e-12)
            if d==w:
                z=np.zeros((b-a+1,n));z[0]=x[a];z[0,e-d:e-d+2]=0
                eps=1e-6
                for j in range(2):
                    z[0,e-d+j]=eps;v=forward(m,S[a],z)[0][e%n]
                    z[0,e-d+j]=-eps;v0=forward(m,S[a],z)[0][e%n]
                    z[0,e-d+j]=0
                    close((v-v0)/(2*eps),out[idx,16+j],atol=1e-8)
        print(i,m,'ok',flush=True)
if __name__=='__main__':
    for i in (0,1,2):compare(i)
