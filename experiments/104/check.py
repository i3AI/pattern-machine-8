import json
from run import *
from functools import lru_cache

def close(a,b):
    np.testing.assert_allclose(a,b,atol=2e-11,rtol=2e-11)
def independent(i,mode):
    # Separate event implementation with explicit delivery, reverse by local
    # matrix products and skew Cayley solves instead of in-place elimination.
    tmax=256
    x,w=world(i);n=len(w)
    fire=schedule(i,tmax)[2][0]
    plane=planes(i)
    p,stats,log,trace=local(mode,x,w,fire,plane,True)
    tally=np.zeros_like(stats);routed=np.full_like(trace,-1.)
    inbox=[{} for _ in range(tmax+1)]
    beta=[None]*n
    def feature(q,j):
        z,s,y,h,e,matrix=past[q]
        if mode==2:return z[j]
        if mode==3:
            m=h[j,5:];return np.r_[m,np.outer(m,m)[np.triu_indices(4)],m**3]
        sign=s[j] if mode!=1 else (1 if z[j]@plane[j]>=0 else -1)
        return np.r_[z[j],z[j]*sign]
    owed=np.zeros((n,2,9,9))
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
        past.append((z,s,y,h,x[t+1]-forecast,v.copy()))
        cnt=tally[t//64]
        for j,packet in inbox[t].items():
            cnt[5]+=1;cnt[6]+=len(packet)
            if not packet:continue
            origins=sorted(packet)
            for q in origins:
                msg=packet[q]
                later[j,q]=msg
                routed[q,j,5]=t;routed[q,j,6:]=msg
                if q>=left[j]:continue
                cnt[0]+=1;cnt[1]+=np.sum((msg-routed[q,j,1:5])**2);cnt[2]+=msg@msg
                if mode==5:
                    zz,ss,yy,_,_,m=past[q]
                    mid=msg@m[j,5:];mid[0]*=ss[j]
                    owed[j,0]+=np.outer(mid,zz[j])
                    owed[j,1,5:]+=np.outer(msg,yy[j])
            if mode!=5:
                mat=np.stack([feature(q,j) for q in origins])
                gmat=np.stack([packet[q] for q in origins])
                if mode==4:gmat=np.roll(gmat,-(len(origins)//2),axis=0)
                k=mat.shape[1]
                beta[j]=np.linalg.lstsq(np.vstack([mat,np.eye(k)]),np.vstack([gmat,np.zeros((k,4))]),rcond=None)[0]
        for j in np.flatnonzero(fire[t]):
            g,r=owed[j].copy();owed[j]=0;da=db=0.;ret=np.zeros(4)
            cnt[7]+=1
            packet=inbox[t+1][(j-1)%n]={}
            for q in range(t,left[j]-1,-1):
                zz,ss,yy,hh,ee,_=past[q]
                e=ee[j];db+=e;da+=e*hh[j,0]
                msg=later.get((j,q))
                if msg is None:
                    cnt[3]+=1
                    msg=feature(q,j)@beta[j] if beta[j] is not None else np.zeros(4)
                    length=np.linalg.norm(msg)
                    if length>1:msg/=length;cnt[4]+=1
                else:cnt[8]+=1
                routed[q,j,0]=t;routed[q,j,1:5]=msg
                back=np.r_[a[j]*e,ret,msg]
                r+=np.outer(back,yy[j])
                mid=v[j].T@back;mid[0]*=ss[j]
                g+=np.outer(mid,zz[j]);dx=u[j].T@mid
                if q:packet[q-1]=dx[5:]
                ret=dx[1:5]
            u[j]=change(u[j],g);v[j]=change(v[j],r)
            a[j]+=.2*np.clip(da/64,-.5,.5);b[j]+=.2*np.clip(db/64,-.5,.5)
            left[j]=t+1
        close(np.column_stack([u.reshape(n,-1),v.reshape(n,-1),a,b,h]),log[t])
    close(trace,routed);close(stats,tally)
if __name__=='__main__':
    for m in range(6):
        independent(0,m)
        print(NAMES[m],flush=True)
    independent(2,0)
    print("Packet reconstruction passed")
