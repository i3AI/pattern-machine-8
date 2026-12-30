from pathlib import Path
import sys,ctypes as ct,hashlib,time
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['L','D','Raw','Private','Relay','Scramble','Paired','Zero']
B=64
CUT=np.array([0,768,832,1600,1664,2432])
NB=int(CUT[-1]);T=NB*B
def cfg(i):return i//2,[16,80][i%2]
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def world(i,donor):
    k,n=cfg(i);x=np.empty((T+1,n));start=np.zeros((n,173))
    with np.load(SOURCE) as f:
        for j,v in enumerate([np.unpackbits(f['text'][k])*2.-1,f['ink'][k].flatten()/127.5-1]):
            x[64*CUT[1+2*j]:64*CUT[2+2*j]]=np.tile(np.resize(v,(2,2048,n))[donor],(2,1))
    for r,a in enumerate(range(0,n,16)):
        rng=lambda j:np.random.default_rng([98000+1000*donor+k,r,j])
        def qr(j):
            q,v=np.linalg.qr(rng(j).normal(size=(16,9,9)))
            return q*np.sign(np.diagonal(v,axis1=-2,axis2=-1))[...,None,:]
        u=qr(22)
        start[a:a+16,:162]=np.stack([u,qr(21)@u.swapaxes(1,2)],axis=1).reshape(16,162)
        pol=np.random.default_rng([98000+k,r,20]).choice([-1.,1.],2)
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
def call(name,ints,*args):
    f=getattr(ct.CDLL(str(BASE/'boundary.so' if name=='roll107' else BASE.parent/'105'/'query.so')),name)
    f.argtypes=[ct.c_int]*len(ints)+[ct.c_void_p]*len(args);f.restype=None
    assert all(a is None or a.flags.c_contiguous for a in args)
    f(*ints,*(a.ctypes.data if a is not None else None for a in args))
def schedule(i,donor,steps=T):
    k,n=cfg(i);rng=lambda j:np.random.default_rng([98000+1000*donor+k,n,j])
    initial=rng(31).integers(1,B+1,n).astype('i')
    p=np.zeros((steps,n),'u1')
    call('timing',[n,steps],initial,p)
    return initial,p

from basis import fingerprint,inherit,match
CHECK=CUT[1::2]*B-64
POS=np.arange(12,2048,16)
SAMPLE=np.array([0,6,14])
def probe(i,j,code):
    k,n=cfg(i);d=[4,8,4][j];s=2049
    x=np.empty((s,n));pol=[]
    for r in range(n//16):
        g=np.random.default_rng([98000+k,r,j,code])
        pi=np.random.default_rng([98000+k,r,20]).choice([-1.,1.],2)
        pol.append(pi)
        v=g.choice([-1.,1.],(s+20,16))
        t=np.arange(s)+20
        src=np.stack([np.where(v[t-d-2,14]>0,v[t-d-2,16-d],v[t-d-2,17-d]),v[t-2,4]],1)
        flip=np.where(g.random((s,2))<.1,-1,1)
        v[21:,[0,6]]=(src*pi*flip)[:-1]
        x[:,16*r:16*r+16]=v[20:]
    x[:,::16]=np.roll(x[:,::16],1,axis=1)
    return x,np.array(pol)
def unpack(state):
    return state[...,:162].reshape(*state.shape[:-1],2,9,9)
def train(x,start,fire,stops=CHECK):
    n=len(start)
    p=np.empty((len(x)-1,n))
    slots=np.full(len(x),-1,'i')
    pick=(stops[:,None]+np.arange(-512,0)).ravel()
    slots[pick]=np.arange(len(pick))
    hist=np.full((len(pick),n,173),np.nan)
    call('train105',[n,len(p),0],fire,x,start,p,slots,hist)
    assert np.isfinite(hist).all() and np.isfinite(p).all()
    views=[];snap=[]
    for a,h in zip(stops,hist.reshape(len(stops),512,n,173)):
        # The actual map at a-1 has never seen x[a]. Advance recurrent
        # state once with x[a-1] and skip the update that requires x[a].
        u=h[...,164:].copy();u[...,0]=x[a-512:a]
        u[...,5:]=np.roll(u[...,5:],1,axis=1)
        q=unpack(h)
        z=np.einsum('tnij,tnj->tni',q[:,:,0],u)
        sgn=np.where(z[...,0]<0,-1.,1.)
        v=q[:,:,1].copy();v[...,0]*=sgn[...,None]
        y=np.einsum('tnij,tnj->tni',v,z)
        np.testing.assert_allclose(h[...,162]*y[...,0]+h[...,163],p[a-512:a],atol=1e-12,rtol=1e-12)
        views.append(v@q[:,:,0])
        state=h[-1].copy();state[:,164:]=y[-1];snap.append(state)
    return p,np.stack(snap),views
def roll(state,x):
    steps,n=x.shape
    p=np.empty((steps,n));hist=np.empty((steps,n,9))
    call('roll107',[n,steps],state,x,p,hist)
    return p,hist
def splice(pair,layout,turn):
    l,d=pair;n=len(l)
    pos=np.arange(n)%16
    who=((pos>=2)&(pos<=5))|((pos>=8)&(pos<=13+2*layout))
    dst=np.roll(who,-1)
    wire=np.broadcast_to(np.eye(4),(n,4,4)).copy()
    wire[who&~dst]=turn[who&~dst]
    wire[dst&~who]=turn[dst&~who].transpose(0,2,1)
    result=np.where(who[:,None],d,l)
    first=unpack(result)[:,0]
    first[:,:,5:]=first[:,:,5:]@np.roll(wire,1,axis=0)
    return result
def action(state,hist,x,d):
    # Scores for a masked pair using one rollout and the exact transpose.
    ts=POS-d-2;n=len(state);u=hist[ts-1].copy()
    q=unpack(state);signs=[]
    for a in range(d+3):
        u[:,:,5:]=np.roll(u[:,:,5:],1,axis=1)
        u[:,:,0]=0
        if not a:
            u[:,:,0]=x[ts]
            u[:,16-d::16,0]=u[:,17-d::16,0]=0.
        z=np.einsum('nij,tnj->tni',q[:,0],u)
        signs.append(np.where(z[:,:,0]<0,-1.,1.));z[:,:,0]=abs(z[:,:,0])
        u=np.einsum('nij,tnj->tni',q[:,1],z)
    g=np.zeros_like(u);g[:,::16,0]=state[::16,162]
    for a in range(d+2,-1,-1):
        dz=np.einsum('nji,tnj->tni',q[:,1],g)
        dz[:,:,0]*=signs[a]
        g=np.einsum('nji,tnj->tni',q[:,0],dz)
        g[:,:,5:]=np.roll(g[:,:,5:],-1,axis=1)
        if a:g[:,:,0]=0
    return np.stack([g[:,16-d::16,0],g[:,17-d::16,0]],-1)
def rotate(k,j,original,jac):
    n=len(original);rng=np.random.default_rng([98000+k,n,j,61])
    q,r=np.linalg.qr(rng.normal(size=(2,n,4,4)))
    R,H=q*np.sign(np.diagonal(r,axis1=-2,axis2=-1))[...,None,:]
    out=np.broadcast_to(np.eye(9),(n,9,9)).copy()
    out[:,1:5,1:5]=H;out[:,5:,5:]=R
    inp=out.copy();inp[:,5:,5:]=np.roll(R,1,axis=0)
    inv=inp.transpose(0,2,1)
    state=original.copy()
    f=unpack(state)
    f[:,0]=f[:,0]@inv;f[:,1]=out@f[:,1]
    state[:,164:]=np.einsum('nij,nj->ni',out,state[:,164:])
    return state,out@jac@inv,R
def descriptor(jac):
    return inherit(*fingerprint(jac,7),4)
def validate(k,j,state,jac,F,stream):
    copy,J,R=rotate(k,j,state,jac)
    G=descriptor(J)
    gap=np.max(abs(G-R@F))
    assert gap<1e-11
    p=roll(state,stream)[0]
    records=[];repro=[]
    for length in (8,40):
        q,s=match(F[:,:,:length],G[:,:,:length])
        records.append(np.column_stack((s,np.max(abs(q-R.transpose(0,2,1)),axis=(1,2)))))
        for turn in [q,R.transpose(0,2,1)]:
            for layout in range(2):
                z=splice([state,copy],layout,turn)
                repro.append(np.max(abs(roll(z,stream)[0]-p)))
    return np.array(records),np.r_[gap,repro]
def align(i,j,snap,F):
    k,n=cfg(i);x=probe(i,j,62)[0][:-1]
    A,B=[roll(state,x)[1][64:,:,5:].transpose(1,2,0) for state in snap]
    perm=np.random.default_rng([98000+k,n,j,64]).permutation(40)
    mats=[];spectra=[]
    for a,b in [(F[0,:,:,:8],F[1,:,:,:8]),(F[0],F[1]),(F[0],F[1][:,:,perm]),(A,B)]:
        t,s=match(a,b)
        mats.append(t);spectra.append(s)
    return np.array(mats),np.array(spectra)
def states(pair,layout,mat):
    n=len(pair[0]);I=np.broadcast_to(np.eye(4),(n,4,4))
    return [*pair,*[splice(pair,layout,r) for r in (I,*mat,np.zeros_like(I))]]
def trial(i,j,snap,mat):
    k,n=cfg(i);d=[4,8,4][j];x,pi=probe(i,j,63)
    src=POS-d-2;z=np.roll(x[POS+1,::16],-1,axis=1)
    labels=np.stack([x[src,16-d::16],x[src,17-d::16],x[src,14::16],z,np.broadcast_to(pi[:,0],z.shape)],-1)
    # Keep all point predictions for both endpoints and population summaries.
    save=[];original=[]
    for layout in (0,1):
        trials=[]
        for m,state in enumerate(states(snap,layout,mat)):
            if layout and m<2:
                trials.append(original[m]);continue
            p,h=roll(state,x[:-1])
            a=action(state,h,x,d)
            endpoint=np.stack([p[:,::16],p[:,6::16]],-1)
            loss=(p-x[1:])**2
            wrong=(p>=0)!=(x[1:]>=0)
            trials.append((endpoint,a,loss.reshape(32,64,n).sum((1,2)),wrong.reshape(32,64,n).sum((1,2)),p[:,14]))
        if not layout:original=trials[:2]
        save.append(trials)
    fields=['pred','slopes','loss','wrong','cuep']
    result={key:np.array([[v[idx] for v in t] for t in save]) for idx,key in enumerate(fields)}
    return dict(**result,label=labels,stream=x.astype('i1'))
def simulate(i):
    k,n=cfg(i);histories=[];copycheck=[]
    live=np.concatenate([l+np.r_[0,63,511,h-l-1] for l,h in zip(CUT[:-1]*B,CUT[1:]*B-1)])
    for donor in (0,1):
        x,start=world(i,donor);first,fire=schedule(i,donor)
        p,snap,J=train(x,start,fire)
        F=np.array([descriptor(jac) for jac in J])
        if not donor:
            for j in range(3):
                copycheck.append(validate(k,j,snap[j],J[j],F[j],probe(i,j,62)[0][:-1]))
        del J
        loss=(p-x[1:])**2;wrong=(p>=0)!=(x[1:]>=0)
        loss[CUT[1:]*64-1]=0;wrong[CUT[1:]*64-1]=0
        histories.append(dict(snap=snap,F=F,first=first,fire=np.packbits(fire,axis=0),
            liveLoss=loss.reshape(NB,64,n).sum(1),liveWrong=wrong.reshape(NB,64,n).sum(1).astype('u1'),
            livex=x[live][:,SAMPLE],livey=x[live+1][:,SAMPLE],livep=p[live][:,SAMPLE]))
        del x,start,fire,p,loss,wrong
    result={z:np.stack([a[z] for a in histories]) for z in histories[0]}
    result.update(live=live,rotation=np.stack([z[0] for z in copycheck]),repro=np.stack([z[1] for z in copycheck]))
    records=[]
    for j in range(3):
        pair=result['snap'][:,j];mat,spec=align(i,j,pair,result['F'][:,j])
        records.append(dict(mat=mat,spec=spec,**trial(i,j,pair,mat)))
    result.update({key:np.stack([a[key] for a in records]) for key in records[0]})
    assert all(np.isfinite(v).all() for v in result.values())
    return result
def job(i):
    start=time.monotonic();a=simulate(i)
    np.savez_compressed(path(i),**a)
    print(i,cfg(i),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
