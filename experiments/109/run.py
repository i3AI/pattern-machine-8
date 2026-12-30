from pathlib import Path
import sys,ctypes as ct,hashlib,time
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Joint','Shuffled','Local','Random','Neutral','Delay','Dense']
B=64
CUT=np.array([0,768,832,1600,1664,2432])
NB=int(CUT[-1]);T=NB*B
def cfg(i):return i//2,[16,80][i%2]
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def world(i):
    k,n=cfg(i);x=np.empty((T+1,n));start=np.zeros((n,173))
    with np.load(SOURCE) as f:
        for j,v in enumerate([np.unpackbits(f['text'][k])*2.-1,f['ink'][k].flatten()/127.5-1]):
            x[64*CUT[1+2*j]:64*CUT[2+2*j]]=np.resize(v,(4096,n))
    for r,a in enumerate(range(0,n,16)):
        rng=lambda j:np.random.default_rng([110000+k,r,j])
        def qr(j):
            q,v=np.linalg.qr(rng(j).normal(size=(16,9,9)))
            return q*np.sign(np.diagonal(v,axis1=-2,axis2=-1))[...,None,:]
        u=qr(22)
        start[a:a+16,:162]=np.stack([u,qr(21)@u.swapaxes(1,2)],axis=1).reshape(16,162)
        pol=rng(20).choice([-1.,1.],2)
        for j,d in [(0,4),(2,8),(4,4)]:
            l,h=B*CUT[j:j+2];s=h-l;g=rng(j)
            v=g.choice([-1.,1.],(s+20,16))
            t=np.arange(s)+20
            first=v[t-d-2,16-d]
            other=v[t-d-2,17-d]
            cue=v[t-d-2,14]
            src=np.stack([np.where(cue>0,first,other),v[t-2,4]],1)
            flip=np.where(g.random((s,2))<.1,-1,1)
            v[21:,[0,6]]=(src*pol*flip)[:-1]
            x[l:h,a:a+16]=v[20:]
    # Each 16-site section ends at the NEXT multiple of 16.
    for j in (0,2,4):
        l,h=B*CUT[j:j+2]
        x[l:h,::16]=np.roll(x[l:h,::16],1,axis=1)
    start[:,162]=.1;x[-1]=x[-2]
    return x,start


SWITCH=960
WARM=832
MUTE=np.r_[960:1088,1568:1600,2400:2432]
SITES=[0,6,14]
MARKS=np.array([0,1,128,640,704,NB-SWITCH])
def upper(i):
    k,n=cfg(i)
    def qr(j):
        g=np.random.default_rng([110000+k,1,108,j])
        q,v=np.linalg.qr(g.normal(size=(n//2,9,9)))
        return q*np.sign(np.diagonal(v,axis1=-2,axis2=-1))[...,None,:]
    u=qr(22)
    return np.stack([u,qr(21)@u.swapaxes(1,2)],axis=1)
def start_state(s):
    a=np.zeros((len(s),188))
    a[:,:162]=s[:,:162];a[:,162:166]=.1
    return a
def insert(s,A=None,eps=.25,dense=None):
    n=len(s)//2
    u=np.zeros((n,188));u[:,162:166]=.1
    q=u[:,:162].reshape(n,2,9,9)
    q[:]=np.eye(9)[[4,1,2,3,0,5,6,7,8]]
    if dense is not None:q[:]=dense
    if A is not None:
        K=np.zeros((n,9,9));K[:,4:,:4]=eps*A/2
        K-=K.transpose(0,2,1).copy()
        q[:,1]=np.linalg.solve(np.eye(9)-K,np.eye(9)+K)@q[:,1]
    u[:,179:183]=np.column_stack((s[:,174].reshape(n,2),s[:,183].reshape(n,2)))
    return np.concatenate((s,u))
def run(x,init,cuts,marks):
    n=x.shape[1];delay=len(init)==n
    assert delay or len(init)==3*n//2
    assert (len(x)-1)%64==0
    blocks=(len(x)-1)//64
    p=np.empty((blocks*64,n));snap=np.empty((len(marks),len(init),188))
    slots=np.full(blocks,-1,'i');slots[cuts]=np.arange(len(cuts))
    record=np.full(blocks+1,-1,'i');record[marks]=np.arange(len(marks))
    alt=np.zeros((0 if delay else len(cuts),64,n))
    energy=np.zeros(len(alt))
    probe=np.zeros((len(cuts) if delay else 0,2,64,n))
    f=ct.CDLL(str(BASE/'grow.so')).grow109
    a=[init,x,p,slots,alt,energy,record,snap,probe]
    assert all(z.flags.c_contiguous for z in a)
    assert init.dtype==x.dtype==np.float64 and init.shape[1]==188
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*len(a);f.restype=None
    f(n,blocks,int(delay),*(z.ctypes.data for z in a))
    assert all(np.isfinite(z).all() for z in a)
    packed=probe.reshape(len(cuts) if delay else 0,2,32,2,n//2,2).transpose(0,1,2,4,3,5).reshape(len(cuts) if delay else 0,2,32,n//2,4)
    return p,snap,packed,alt,energy

from algebra import apply,trans,route,outer
def coefficient(A,X,G,local=False):
    h=np.zeros(A.shape[:2]);pieces=np.zeros(len(A));tape=[]
    for x,g in zip(X,G):
        z=h.copy()
        z[:,0]=abs(h[:,0]);u=apply(A,x)
        pieces-=(g*trans(A,z+u/2)).sum(1)
        tape.append((x,g,h,z,u))
        h=route(z+u)
    r=np.zeros_like(h);grad=np.zeros_like(A)
    for x,g,h,z,u in tape[::-1]:
        w=apply(A,g)
        grad+=outer(r,x)-outer(z,g)-(outer(u,g)+outer(w,x))/2
        if not local:
            dh=r-w
            dh[:,0]*=np.where(h[:,0]<0,-1.,1.)
            r=route(dh,-1)
    return pieces,grad
def normalize(A,prev):
    length=np.linalg.norm(A,axis=(1,2),keepdims=True)
    return np.divide(A,length,out=prev.copy(),where=length>0)
def learn(k,probes):
    n=probes.shape[3]
    A=np.random.default_rng([110000+k,109,1]).normal(size=(n,5,4))
    A=normalize(A,A)
    pieces=[]
    rng=np.random.default_rng([110000+k,109,2])
    a=np.stack([A]*4);allA=[a.copy()]
    for X,G in probes:
        shuf=np.stack([rng.permutation(32) for j in range(n)])
        GS=G[shuf.T,np.arange(n)]
        parts=[]
        for m in range(4):
            s,grad=coefficient(a[m],X,GS if m==1 else G,local=m==2)
            parts.append(s)
            if m<3:a[m]=normalize(a[m]+(.2/32)*grad,a[m])
        pieces.append(parts);allA.append(a.copy())
    return np.array(allA),np.array(pieces)

def simulate(i):
    k,n=cfg(i)
    x,v=world(i)
    y=x[1:]
    # The final prefix update sees the first reading at tick 61440 as its label.
    # No prediction originating on or after that tick enters the direction.
    b=SWITCH*B
    p,sn,probe,_,_=run(x[:b+1],start_state(v),np.arange(WARM,SWITCH),[WARM,SWITCH])
    A,parts=learn(k,probe)
    initial=[insert(sn[-1],a) for a in A[-1]]+[insert(sn[-1]),sn[-1],insert(sn[-1],dense=upper(i))]
    targets=y[b:]
    ends=(CUT[3:]-SWITCH)*B-1
    first=x[b:b+65]
    frozen,_,probes,_,_=run(first,sn[-1],[0],[])
    X,G=probes[0]
    estimate=np.stack([coefficient(a,X,G)[0] for a in A[-1]])
    before=(p-y[:b])**2
    miss=(p>=0)!=(y[:b]>=0)
    before[B*CUT[1:3]-1]=0;miss[B*CUT[1:3]-1]=0
    out=dict(prefixloss=before.reshape(SWITCH,B,n).sum(1),prefixwrong=miss.reshape(SWITCH,B,n).sum(1).astype('u1'),
        seedstate=sn,A=A,parts=parts,estimate=estimate,marks=MARKS,cuts=MUTE)
    sel=[]
    for l,h in zip([0,768,832,960,1088,1600,1664],[768,832,960,1088,1600,1664,NB]):
        sel.extend([l*B,l*B+63,l*B+64,h*B-2])
    scores=[];sign=[];samples=[];raw=[];muted=[];energies=[];altloss=[];altwrong=[]
    mute_ticks=(MUTE-SWITCH)[:,None]*64+np.arange(64)
    positions=mute_ticks.ravel()
    valid=~np.isin(positions,ends)
    for m,s in enumerate(initial):
        a,states,_,alt,energy=run(x[b:],s,[] if m==5 else MUTE-SWITCH,MARKS)
        out['snap'+str(m)]=states
        if m==5:
            equal=np.testing.assert_array_equal
            equal(a[:64],frozen)
            alt=a[mute_ticks]
            energy=np.zeros(len(MUTE))
        if m==4:
            np.testing.assert_array_equal(energy,0)
            np.testing.assert_array_equal(alt,a[mute_ticks])
            np.testing.assert_array_equal(a[:64],frozen)
        err=(a-targets)**2;wrong=(a>=0)!=(targets>=0)
        err[ends]=0;wrong[ends]=0
        scores.append(err.reshape(-1,B,n).sum(1))
        sign.append(wrong.reshape(-1,B,n).sum(1).astype('u1'))
        r=(alt-targets[mute_ticks])**2
        w=(alt>=0)!=(targets[mute_ticks]>=0)
        r.reshape(-1,n)[~valid]=0;w.reshape(-1,n)[~valid]=0
        if m==0:
            delta=(r[:,:,0]-err[mute_ticks,0]).ravel()
            extremes=[]
            for lo,hi in [(960,1088),(1568,1600),(2400,2432)]:
                mask=np.flatnonzero(valid & (positions>=(lo-SWITCH)*64)&(positions<(hi-SWITCH)*64))
                extremes.extend([mask[delta[mask].argmax()],mask[delta[mask].argmin()]])
            sel=np.array(sel+[int(positions[j]+b) for j in extremes])
        altloss.append(r.sum(1));altwrong.append(w.sum(1).astype('u1'));energies.append(energy)
        samples.append(np.concatenate([p[:,SITES],a[:,SITES]])[sel])
        muted.append(alt.reshape(-1,n)[extremes][:,SITES])
        raw.append(a[:64])
    out.update(t=sel,x=x[sel][:,SITES],y=y[sel][:,SITES],p=samples,muted=muted,
        first=raw,loss=scores,wrong=sign,altloss=altloss,altwrong=altwrong,energy=energies)
    return out
def job(i):
    start=time.monotonic()
    np.savez_compressed(path(i),**simulate(i))
    print(i,cfg(i),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
