"""Compare online operations with batch 130 on the same observations and dense propagation."""
from precheck import *
from copy import deepcopy

def dense(tr,n):
    r=n//2-2
    x=np.zeros((2*n-4,n));x[:n]=np.eye(n)
    for i in range(r):x[n+2*i:n+2*i+2]=tr.T[i,0]@x[4*i:4*i+4]
    out=x.copy()
    for i in reversed(range(r+1)):
        sl=slice(4*i,4*i+4)
        gain=np.clip(tr.cv[i,0]/tr.cv[i,1],0,1) if tr.cv[i,1]>0 else 0
        out[sl]=gain*tr.W[sl,:4]@x[sl]
        if i<r:out[sl]+=tr.T[i,1].T@out[n+2*i:n+2*i+2]
    return out[:n]

def check(m):
    i=0;n=16;L=32768;s=n//4
    data,coin,g,side=attention(i,0)
    role,wire=evaluate(side,len(data),n,None)
    a=System(i,m);u=deepcopy(a.u);V=np.ones(n)
    last=np.zeros((s,4,4));stats=np.zeros((2,s,2))
    rows=[];scores=[];prior=np.zeros(n)
    for l in range(0,L,512):
        J=dense(a.a.tree,n);sl=slice(l,l+512);trace=np.empty((16,2,4*n))
        r=a.step(data[sl],coin[sl],wire[sl],trace)
        out=np.zeros((9,8));reg=g.astype(np.int32)
        measure(n,*ptr(r,reg,role[sl],out,prior))
        rows.append(trace);scores.append(out)
        x,p,y,b,f,h,c,bid,v,outer,inner,changed=r.transpose(1,0,2)
        err=(y-p)*b
        eq(v[0],V);V=v[-1]+b[-1]*(err[-1]**2-v[-1])/32
        eq(v[1:],v[:-1]+b[:-1]*(err[:-1]**2-v[:-1])/32)
        eq(bid,(outer+changed)*v)
        eq(f,np.clip(p+h*c,-1,1))
        eq((outer+inner)[0],(J**2).sum(0))
        for t in range(16):
            k=slice(t*32,t*32+32)
            P,Z=trace[t].reshape(2,s,4,4)
            E=err[k].reshape(32,s,4)
            X=x[k].reshape(32,s,4)
            eq(Z,np.einsum('tsi,tsj->sij',E,X)/16)
            for j,B in enumerate([P,last]):
                gain=np.clip(stats[j,:,0]/np.where(stats[j,:,1]>0,stats[j,:,1],1),0,4)
                proj=.5*np.einsum('sij,tsj->tsi',B,X)
                if j==0:
                    eq(h[k],np.repeat(gain,4)[None,:]+np.zeros((32,n)))
                    eq(c[k],proj.reshape(32,n))
                if t==0 and j==(m==2):
                    D=J.copy()
                    for site in range(s):
                        q=slice(site*4,site*4+4)
                        if m!=1:D[q,q]+=.5*gain[site]*B[site][:,np.arange(4)^(m==3)]
                    eq((outer+changed)[0],(D**2).sum(0))
                stats[j]=.75*stats[j]+np.stack(((proj*E).sum((0,2)),(proj**2*b[k].reshape(32,s,4)).sum((0,2))),1)
            last=Z
        if l%16384==15872:
            preds,obs=np.concatenate(rows).transpose(1,0,2)
            obs=obs.copy();eq(ch.Upper.step(u,obs,obs)[0],preds);rows=[]
        # Independently reconstruct score for delayed sites and access across boundaries.
        if l==0:old=np.zeros((1,n))
        use=np.vstack((old,b[:-1])).reshape(512,s,4)
        old=b[-1:].copy()
        h0=use[np.arange(512)[:,None],np.arange(s),side[sl]]
        for group in [1,3,5,6,7,8]:
            ix=g[2::4]==(group if group<=3 else 1 if group<=6 else 3)
            valid=np.broadcast_to(ix,(512,s)).copy()
            if group>=5:valid&=(role[sl]>=0)&((role[sl]>=2)==(group%2==1))
            pick=np.repeat(valid,4,1)&(np.arange(n)%4>=2)
            q=(y-f)**2
            access=valid&(role[sl]>=0)
            eq(out[group,:6],[q[pick].sum(),(q*(1-b))[pick].sum(),((y-p)**2)[pick].sum(),pick.sum(),2*h0[access].sum(),2*access.sum()])
    a.close()
    print(NAMES[m],'both clocks, calibration, bids, access and loss verified',flush=True)

if __name__=='__main__':
    for m in range(4):check(m)
