import json
from run import *
from functools import lru_cache

def close(a,b):
    np.testing.assert_allclose(a,b,atol=2e-11,rtol=2e-11)
def independent(i,mode):
    # Separate event implementation with explicit delivery, reverse by local
    # matrix products and skew Cayley solves instead of in-place elimination.
    tmax=192
    x,w=world(i);n=len(w)
    fire=schedule(i,tmax)[2][mode]
    p,log,dy=compute(mode,x,w,fire,True)
    u=w[:,:81].reshape(n,9,9).copy();v=w[:,81:162].reshape(n,9,9).copy()
    h=np.zeros((n,9));a=w[:,162].copy();b=w[:,163].copy()
    left=np.zeros(n,int);later={}
    eye=np.eye(9)
    def change(q,g):
        r=g@q.T
        r=(r-r.T)*(.1/max(64,2*np.linalg.norm(g)))
        return np.linalg.solve(eye-r,(eye+r)@q)
    past=[]
    for t in range(tmax):
        z=h.copy();z[:,0]=x[t];z[:,5:]=np.roll(h[:,5:],1,axis=0)
        y=np.einsum('nij,nj->ni',u,z)
        s=np.where(y[:,0]<0,-1.,1.)
        y[:,0]=np.abs(y[:,0])
        h=np.einsum('nij,nj->ni',v,y)
        forecast=a*h[:,0]+b;close(forecast,p[t])
        past.append((z,s,y,h,x[t+1]-forecast))
        for j in np.flatnonzero(fire[t]):
            g=np.zeros((9,9));r=g.copy();da=db=0.;ret=np.zeros(4)
            for q in range(t,left[j]-1,-1):
                zz,ss,yy,hh,ee=past[q]
                e=ee[j];db+=e;da+=e*hh[j,0]
                val=later.get((j,q))
                msg=val[1] if val and val[0]<=t and mode!=4 else np.zeros(4)
                back=np.r_[a[j]*e,ret,msg]
                r+=np.outer(back,yy[j])
                mid=v[j].T@back;mid[0]*=ss[j]
                g+=np.outer(mid,zz[j]);dx=u[j].T@mid
                close(dx,dy[q,j])
                later[(j-1)%n,q-1]=(t+1,dx[5:])
                ret=dx[1:5]
            u[j]=change(u[j],g);v[j]=change(v[j],r)
            a[j]+=.2*np.clip(da/64,-.5,.5);b[j]+=.2*np.clip(db/64,-.5,.5)
            left[j]=t+1
        close(np.column_stack([u.reshape(n,-1),v.reshape(n,-1),a,b,h]),log[t])
def original(i):
    assert cfg(i)[1]==16
    x,start=world(i)
    u=start[:,:162].copy()
    fore=np.empty((T,16));ids=np.full(T,-1,'i')
    call('unit100',[0,NB,4],x,u,ids,fore,None,None,None)
    actual=compute(5,x,start,schedule(i)[2][5])[0]
    np.testing.assert_array_equal(actual,fore)
def paths(i):
    k,n=cfg(i);s=load(i)
    for m in range(6):
        release=[np.flatnonzero(v) for v in np.unpackbits(s['fire'][m],axis=0).T]
        for block in [0,735,832,1578,2431]:
            d=8 if 832<=block<1600 else 4
            sums=np.zeros(5,int)
            @lru_cache(None)
            def end(site,t):
                f=release[site];idx=f.searchsorted(t)
                return int(f[idx]) if idx<len(f) else T
            @lru_cache(None)
            def path(site,t,j,h):
                if end(site,t)==T:return False
                if h==0:return j==0
                if j<h and end(site,t)==end(site,t-1) and path(site,t-1,j,h-1):return True
                if not j or m==4:return False
                prev=(site-1)%n
                ok=(end(prev,t-1)==end(site,t)) if m==5 else end(prev,t-1)>end(site,t)
                return ok and path(prev,t-1,j-1,h-1)
            for t in range(block*64,(block+1)*64):
                if block in (0,832) and t%64<d+2 or t==T-1:continue
                for site in range(0,n,16):
                    a=path(site,t,d,d+2);b=path(site,t,d-1,d+1+int(d==4));c=path(site,t,2,2 if d==8 else d+2)
                    sums+=[a,b,c,a and b and c,path(site+6,t,2,2)]
            np.testing.assert_array_equal(sums,s['access'][m,block])
def intervals():
    summary=json.loads((BASE/'summary.json').read_text())
    rng=np.random.default_rng(913)
    sample=rng.choice(12,size=(20000,12))
    for j,n in enumerate((16,48,80)):
        a=[]
        for k in range(12):
            s=load(3*k+j);r=[s['loss'][:,h-32:h,::16].sum((1,2))/((n//16)*2047) for h in [768,1600,2432]]
            a.append(np.mean(r,axis=0))
        a=np.array(a)
        q=summary[str(n)]['windows']['Far late']['loss']
        close(q['mean'],a.mean(0))
        for m in range(7):
            d=a[:,m]-a[:,0];lo,hi=np.percentile(d[sample].mean(1),[2.5,97.5])
            e=q['diff'][m];close([lo,hi,d.mean()],[e['lo'],e['hi'],e['mean']])
if __name__=='__main__':
    for i in [0,1,2]:
        independent(i,0)
        if i==0:
            for mode in (1,2,3,4):independent(i,mode)
            original(i)
        paths(i)
        print('Verified trajectory and paths',i,flush=True)
    intervals()
    print('Verified primary intervals')
