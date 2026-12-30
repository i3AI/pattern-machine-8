from pathlib import Path
import sys,ctypes as ct,hashlib,time
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Use','Both','Own','Remove','Frozen','One','Delay','Flat']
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
        rng=lambda j:np.random.default_rng([100000+k,r,j])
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

def depth(m):return [2,2,2,2,2,1,0,0][m]
def initial(i,start):
    k,n=cfg(i);units=[]
    for l in range(3):
        z=np.zeros((n>>l,188));z[:,162:166]=.1
        if not l:z[:,:162]=start[:,:162]
        else:
            def qr(j):
                g=np.random.default_rng([100000+k,l,108,j])
                q,v=np.linalg.qr(g.normal(size=(n>>l,9,9)))
                return q*np.sign(np.diagonal(v,axis1=-2,axis2=-1))[...,None,:]
            u=qr(22)
            z[:,:162]=np.stack([u,qr(21)@u.swapaxes(1,2)],axis=1).reshape(n>>l,162)
        units.append(z)
    return np.concatenate(units)
def tower(x,init,m,cuts,marks):
    blocks=(len(x)-1)//64;n=x.shape[1]
    nodes=sum(n>>l for l in range(depth(m)+1))
    p=np.empty((blocks*64,n));stats=np.zeros((blocks,2,9))
    slots=np.full(blocks,-1,'i');slots[cuts]=np.arange(len(cuts))
    record=np.full(blocks+1,-1,'i');record[marks]=np.arange(len(marks))
    snap=np.zeros((len(marks),nodes,188))
    alt=np.zeros((len(cuts),2,64,n))
    f=ct.CDLL(str(BASE/'tower.so')).tower108
    a=[init,x,p,slots,alt,stats,record,snap]
    assert all(z.flags.c_contiguous for z in a)
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*len(a);f.restype=None
    f(n,blocks,m,*(z.ctypes.data for z in a))
    assert all(np.isfinite(z).all() for z in [p,stats,snap,alt])
    return p,stats,alt,snap
def simulate(i):
    k,n=cfg(i)
    x,start=world(i);init=initial(i,start)
    cuts=np.concatenate([np.arange(h-32,h) for h in CUT[1:]])
    marks=np.array([1,2,769,833,1665,2432])
    loss=[];wrong=[];stats=[];altloss=[];altwrong=[];examples=[];snap=[]
    sites=[0,6,14]
    ctick=cuts[:,None]*B+np.arange(B)
    frozen=[];exposed=[]
    for m in range(8):
        p,s,a,states=tower(x,init,m,cuts,marks)
        y=x[1:]
        e=(p-y)**2;w=(p>=0)!=(y>=0)
        e[B*CUT[1:]-1]=0;w[B*CUT[1:]-1]=0
        loss.append(e.reshape(NB,B,n).sum(1))
        wrong.append(w.reshape(NB,B,n).sum(1).astype('u1'))
        truth=y[ctick][:,None]
        # Unavailable cuts store the intact forecast and must be omitted from contrasts.
        a[:,depth(m):]=p[ctick][:,None]
        ae=(a-truth)**2;aw=(a>=0)!=(truth>=0)
        ae[31::32,:,-1]=0;aw[31::32,:,-1]=0
        # Save block sums for far, short and population.
        altloss.append(np.stack([ae[:,:,:,j].mean(3).sum(2) for j in [slice(0,None,16),slice(6,None,16),slice(None)]],-1))
        altwrong.append(np.stack([aw[:,:,:,j].mean(3).sum(2) for j in [slice(0,None,16),slice(6,None,16),slice(None)]],-1))
        examples.append(p[:,sites]);stats.append(s)
        if m==0:
            far=p[ctick,0]
            exposed=(a[:,:,:,0]-truth[:,:,:,0])**2-(far[:,None]-truth[:,:,:,0])**2
        frozen.append(a[:,:,:,sites])
        snap.append(states)
        del e,p,w,ae,aw,a
    samples=[];replay=[]
    for j,(l,h) in enumerate(zip(CUT[:-1],CUT[1:])):
        samples.extend([l*B,l*B+63,l*B+64,l*B+511,h*B-2])
        sel=ctick[j*32:j*32+32].flatten()[:-1]
        for lev in range(2):
            delta=exposed[j*32:j*32+32,lev].flatten()[:-1]
            replay.extend([sel[delta.argmax()],sel[delta.argmin()]])
    t=np.array(samples+replay);flat=ctick.ravel()
    af=np.stack(frozen).transpose(0,2,1,3,4).reshape(8,2,-1,3)
    return dict(t=t,cuts=cuts,marks=marks,x=x[t][:,sites],y=x[t+1][:,sites],p=np.stack(examples)[:,t],
        cutp=af[:,:,np.searchsorted(flat,replay)],loss=loss,wrong=wrong,stats=stats,
        altloss=altloss,altwrong=altwrong,**{f'snap{m}':s for m,s in enumerate(snap)})
def job(i):
    start=time.monotonic()
    np.savez_compressed(path(i),**simulate(i))
    print(i,cfg(i),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
