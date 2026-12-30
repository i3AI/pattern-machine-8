from score import *
from itertools import product
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
def inspect(i,m):
    _,n=cfg(i);K=n//2
    inp=world(i);x=inp[0];a=load(i);nb=310 if n==16 else 38
    act=a['action'][0].astype('i')
    p,r,s,z,muted,prev,log,trace=compute(i,inp,m,act,True,nb)
    l=((p-x[1:nb*64+1])**2).reshape(nb,64,n)
    eq(l.sum(1),a['loss'][m,:nb])
    eq(((p>=0)!=(x[1:nb*64+1]>=0)).reshape(nb,64,n).sum(1),a['wrong'][m,:nb])
    t=135;new=x.copy();new[t:]*=-1
    eq(compute(i,(new,*inp[1:]),m,act,nb=4)[0][:t],p[:t])
    odd=np.arange(1,n,2)
    def route(mapping):
        src=np.tile(np.arange(n)[:,None],(1,9));src[:,5:]=(src[:,5:]-1)%n
        src[odd,8]=2*(abs(mapping)-1)
        sign=np.ones((n,9));sign[odd,8]=np.sign(mapping)
        return (src,np.arange(9)[None,:]),sign
    for b in [0,11,31]+([225,275] if nb>300 else [])+list(np.where(z[:-1,3]>0)[0][:3]+1):
        op=log[b];q=op[:,:162].reshape(n,2,9,9);gain=op[:,162]
        data=x[b*64:b*64+65]
        def roll(mapping,mute=False):
            state=op[:,164:].copy();ix,sign=route(mapping)
            if mute:sign[odd,8]=0
            tape=[]
            for v in data[:64]:
                u=state[ix]*sign;u[:,0]=v
                raw=(q[:,0]@u[...,None])[...,0]
                mid=raw.copy();mid[:,0]=abs(mid[:,0])
                state=(q[:,1]@mid[...,None])[...,0]
                tape.append((u,raw,mid,state))
            out=np.array([f[-1][:,0] for f in tape])*gain+op[:,163]
            return tape,data[1:]-out
        tape,e=roll(r[b]);ix,sign=route(r[b])
        eq(tape[-1][-1],log[b+1,:,164:])
        eq(e,data[1:]-p[64*b:64*b+64])
        if m==0:
            eq((roll(r[b],True)[1]**2).sum(0),a['muted'][b])
            if b and np.any(r[b]!=r[b-1]):eq((roll(r[b-1])[1]**2).sum(0),a['prev'][b])
        grad=np.zeros_like(q);cost=np.zeros((n,9));delta=cost.copy()
        for t in range(63,-1,-1):
            u,raw,mid,out=tape[t]
            deriv=np.ones((n,9));deriv[raw<0]=-1;deriv[:,1:]=1
            jac=(q[:,1]*deriv[:,None,:])@q[:,0]
            delta[:,0]=gain*e[t];cost[:,0]=gain**2
            grad[:,1]+=delta[:,:,None]*mid[:,None,:]
            grad[:,0]+=(np.einsum('sij,si->sj',q[:,1],delta)*deriv)[:,:,None]*u[:,None,:]
            inpgrad=np.einsum('sij,si->sj',jac,delta)
            price=np.einsum('sij,si->sj',jac**2,cost)[:,1:].mean(1)
            if m<4:
                g=inpgrad[odd,8];c=price[odd]
                if m==1:c=np.zeros(K)
                if m==2:g=jac[odd,0,8]*delta[odd,0];c=jac[odd,0,8]**2*cost[odd,0]
                eq(trace[b,t],np.stack([u[odd,8],g,c,data[t+1,odd]],1))
            delta[ix]=inpgrad*sign
            if m==9:delta[:,5:]=0
            cost[ix]=price[:,None]
        h=grad@q.swapaxes(-1,-2)
        omega=.1*(h-h.swapaxes(-1,-2))/np.maximum(64,2*np.linalg.norm(grad,axis=(-1,-2),keepdims=True))
        update=np.linalg.solve(np.eye(9)-omega,(np.eye(9)+omega)@q)
        eq(log[b+1,:,:162],update.reshape(n,-1))
        eq(log[b+1,:,162],gain+.2*np.clip((e*np.array([v[-1][:,0] for v in tape])).mean(0),-.5,.5))
        eq(log[b+1,:,163],op[:,163]+.2*np.clip(e.mean(0),-.5,.5))
        if m>=4:continue
        for j,pair in enumerate(inp[2][b].reshape(-1,2)):
            choices=[]
            for half in np.split(trace[b][:,pair],2):
                y,g,u,target=half.transpose(2,0,1)
                def value(v):
                    if m==3:return np.sum((v*target).sum(0)/np.sqrt((v*v).sum(0)*(target*target).sum(0)))
                    d=v-y
                    return (d*g-.5*u*d*d).sum()
                opts=list(product([-1,1],repeat=2))
                candidate,orientation=max((value(y[:,::-1]*a),a) for a in opts)
                choices.append(orientation if candidate>max(value(y*a) for a in opts) else (0,0))
            eq(s[b,2*j:2*j+2],choices[0] if choices[0]==choices[1] else [0,0])
def verify():
    z=json.loads((BASE/'summary.json').read_text())
    for off,n in enumerate([16,48]):
        saved=[];hits=[]
        for i in range(off,24,2):
            a=load(i);e=cuts(n);g=world(i)[3];v=[];match=[]
            for j in [0,2,4]:
                l=e[j+1]-32;h=e[j+1];ix=np.array([x for x in range(2,n,4) if x!=6])
                err=a['loss'][:,l:h].sum(1)-a['cross'][:,j]
                v.append(err[:,ix].mean(1)/2047)
                match.append(np.mean([abs(a['ports'][:,l:h,(w-1)//2])==g[l:h,(w-1)//2] for w in ix],(0,2)))
            saved.append(np.mean(v,0));hits.append(np.mean(match,0))
        h=z[str(n)+'-Far-late']
        eq(h['match'],np.mean(hits,0));eq(h['mse'],np.mean(saved,0))
        ix=np.random.default_rng(911).integers(12,size=(20000,12))
        for j,y in enumerate(h['diff']):
            sample=np.array(saved)[:,j]-np.array(saved)[:,0]
            eq(sample,y['values']);eq([y['lo'],y['hi']],np.percentile(sample[ix].mean(1),[2.5,97.5]))
if __name__=='__main__':
    for m in range(10):inspect(0,m)
    for m in [0,1,2,3,9]:inspect(1,m)
    verify()
    print('Independent wiring, trajectories, gradients, prices, signed comparisons, interventions, match rates and intervals verified')
