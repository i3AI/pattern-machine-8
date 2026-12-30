"""Rebuild four-site Repeat from prequential evidence and independent block algebra."""
from precheck import *
def normal(v,old=0):
    n=np.linalg.norm(v,axis=-1,keepdims=True)
    return np.where(n>=1.e-10,v/np.where(n>=1.e-10,n,1.),old)
def gain(g):
    return np.clip(g[...,0]/np.where(g[...,1]>0,g[...,1],1),0,4)[...,None]
def replay(i=0):
    n=16;s=n//4;length=128
    agent=System(i,0)
    start=agent.state()
    snaps=np.empty((32*length,3,s,112))
    # Do not trust examples as observations. Regenerate the source and derive each mask.
    samples=[];data=[];coins=[]
    for k,(x,c,g,truth) in zip(range(length),link(i,0)):
        a=np.zeros((1024,10,n,12))
        agent.run(x,c,g,np.arange(1024,dtype=np.int32),a,snaps[32*k:32*k+32])
        samples.append(a[:,0].copy());data.append(x);coins.append(c)
    agent.close()
    frame(snaps)
    data=np.concatenate(data).reshape(-1,32,s,4)
    coins=np.concatenate(coins).reshape(-1,32,s,2)
    samples=np.concatenate(samples).reshape(-1,32,s,4,12)
    readings=data
    idx=np.arange(s)[:,None]^np.arange(4)
    for level in range(3):
        stride=32**level
        states=np.concatenate([start[None,level],snaps[stride-1::stride,level]])
        init0=init(i)[level]
        eq(init0[:,4:],states[0,:,:64]);eq(init0[:,:4],states[0,:,64:68])
        x0=np.zeros((s,4));var=np.ones((s,4,2))
        code=[];xx=[];yy=[];mm=[];signals=[];mom=[]
        for k,y in enumerate(readings):
            prev=states[k];end=states[k+1]
            basis=prev[:,:64].reshape(s,4,16)
            u=prev[:,64:68]
            w=prev[:,72:88].reshape(s,4,4)
            op=prev[:,88:104].reshape(s,4,4)
            g=prev[:,108:112].reshape(s,2,2)
            a,b=gain(g).transpose(1,0,2)
            # The recorded input stream is checked below against each completion.
            x=samples[k,...,0] if level==0 else np.concatenate([x0[None],y[:-1]])
            eq(x[0],x0)
            msg=np.einsum('tsj,sj->ts',x,u)
            raw=np.einsum('tsk,sjk->tsj',msg[:,idx],w)
            clip=lambda v:v if level else np.clip(v,-1,1)
            p=clip(a*raw)
            v=np.einsum('tsj,sij->tsi',x,op)
            f=clip(p+b*v)
            if level==0:
                W=a[:,:,None]*w[:,:,0:1]*u[:,None,:]+b[:,:,None]*op
                bids=(var[:,:,0]/var[:,:,1])*(W*W).sum(1)
                diff=bids[:,::2]-bids[:,1::2]
                m=np.zeros_like(x)
                m[:,:,::2]=coins[k]<(.5+.25*np.sign(diff));m[:,:,1::2]=1-m[:,:,::2]
                q=samples[k]
                for column,value in [(1,p),(2,y),(3,m),(4,f),(5,np.broadcast_to(b,x.shape)),(6,v),(11,np.broadcast_to(bids,x.shape))]:
                    eq(q[...,column],value)
                eq(q[...,7:11],np.broadcast_to(op,(32,s,4,4)))
                var=.75*var+np.stack([((y-f)**2*m).sum(0),m.sum(0)],-1)
                eq(x[1:],np.where(m[:-1],y[:-1],f[:-1]))
            else:
                m=np.ones_like(y)
                basis0=snaps[np.arange(k*32,(k+1)*32)*stride//32-1,level-1,:,:64].reshape(32,s,4,16)
                expected=np.einsum('tsj,tsji->tsi',f,basis0)
                lower=snaps[np.arange(k*32,(k+1)*32)*stride//32-1,level-1,:,88:104]
                eq(expected[1:] if k==0 else expected,lower[1:] if k==0 else lower)
                if k==0:eq(expected[0],0.)
            x0=np.where(m[-1],y[-1],f[-1])
            eq(x0,end[:,68:72])
            pairs=np.stack([raw*y,raw*raw,v*(y-p),v*v],axis=-1)
            eq(end[:,108:112],prev[:,108:112]*.75+(pairs*m[...,None]).sum((0,2)))
            xx.append(x);yy.append(y);mm.append(m);signals.append(msg)
            if k%4==3:
                source=np.concatenate(signals);dest=np.concatenate(yy);cover=np.concatenate(mm)
                vector=np.einsum('tsj,ts->sj',np.concatenate(xx),source)
                eq(end[:,64:68],normal(u+normal(vector),u))
                top=np.einsum('tsj,tsk->sjk',cover*dest,source[:,idx])
                bot=np.einsum('tsj,tsk->sjk',cover,source[:,idx]**2)
                eq(end[:,72:88],(top/np.where(bot>0,bot,1.)).reshape(s,16))
                xx=[];yy=[];signals=[];mm=[]
            else:eq(end[:,64:68],u);eq(end[:,72:88],prev[:,72:88])
            if level<2:
                energy=(x*x).sum((0,2))
                M=4*np.einsum('tsi,tsj->sij',m*(y-p),x)/np.where(energy>0,energy,1.)[:,None,None]
                M=M.reshape(s,16);z=np.einsum('sji,si->sj',basis,M)
                eq(z,end[:,104:108])
                code.append(z);mom.append(z[:,:,None]*M[:,None,:])
                if k%128==127:
                    temp=normal(basis+normal(sum(mom)),basis)
                    Q,R=np.linalg.qr(temp.transpose(0,2,1))
                    B=Q.transpose(0,2,1)*np.sign(R.diagonal(axis1=1,axis2=2))[:,:,None]
                    eq(B.reshape(s,64),end[:,:64]);mom=[]
                else:eq(prev[:,:64],end[:,:64])
        print(level,len(readings)*32,'local steps independently checked',flush=True)
        readings=np.array(code).reshape(-1,32,s,4)
if __name__=='__main__':replay()
