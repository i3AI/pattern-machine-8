from score import *
def eq(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=1e-8)
def step(op,mapping,data,learn=True,trace=None):
    n=len(mapping)*2;odd=np.arange(1,n,2)
    def route(mapping):
        src=np.tile(np.arange(n)[:,None],(1,9));src[:,5:]=(src[:,5:]-1)%n
        src[odd,8]=2*(abs(mapping)-1)
        sign=np.ones((n,9));sign[odd,8]=np.sign(mapping)
        return (src,np.arange(9)[None,:]),sign
    q=op[:,:162].reshape(n,2,9,9);gain=op[:,162]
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
    tape,e=roll(mapping);ix,sign=route(mapping)
    new=op.copy();new[:,164:]=tape[-1][-1]
    if not learn:return new,e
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
        if trace is not None:eq(trace[t],np.column_stack([u[odd],inpgrad[odd],price[odd]]))
        delta[ix]=inpgrad*sign
        cost[ix]=price[:,None]
    h=grad@q.swapaxes(-1,-2)
    omega=.1*(h-h.swapaxes(-1,-2))/np.maximum(64,2*np.linalg.norm(grad,axis=(-1,-2),keepdims=True))
    update=np.linalg.solve(np.eye(9)-omega,(np.eye(9)+omega)@q)
    new[:,:162]=update.reshape(n,-1)
    new[:,162]+=.2*np.clip((e*np.array([v[-1][:,0] for v in tape])).mean(0),-.5,.5)
    new[:,163]+=.2*np.clip(e.mean(0),-.5,.5)
    return new,e
def score(tr,v):
    m=tr[:,8];g=tr[:,17];u=tr[:,18]
    values=[]
    for sign in [1,-1]:
        d=sign*v-m
        h=sign*v[:,None]*tr[:,9:17]-(g-u*d)[:,None]*tr[:,:8]
        l,r=h.reshape(2,32,8).mean(1)
        values.append(((d*g-u*d*d/2).mean(),sign,.2*l@r,.1*(l@l+r@r)))
    return max(values,key=lambda x:x[0])
def inspect(i):
    k,n=cfg(i);a=load(i);inp=world(i);x=inp[0]
    nb=int(cuts(n)[-1]);small=46
    for m in [0,1,2]:
        p,r,z,log,trace=live(i,inp,m,small,True)
        eq(((p-x[1:small*64+1])**2).reshape(small,64,n).sum(1),a['loss'][m,:small])
        t=199;xx=x.copy();xx[t:]*=-1
        eq(live(i,(xx,*inp[1:]),m,4)[0][:t],p[:t])
        for b in (1,9,27,39):
            new,e=step(log[b-1],r[b],x[64*b:64*b+65],trace=trace[b])
            eq(new,log[b]);eq(e,x[b*64+1:b*64+65]-p[b*64:b*64+64])
            for j,(l,q) in enumerate(inp[2][b].reshape(-1,2)):
                def both(i,j):
                    y=trace[b,:,i]
                    alt=score(y,trace[b,:,j,8]);own=score(y,y[:,8])
                    return alt[1],np.delete(np.subtract(alt,own),1)
                u,du=both(l,q);v,dv=both(q,l)
                eq(np.r_[u,v,du+dv],a['bids'][m,b,j])
    p,r,z,log,_=live(i,inp,0)
    eq(p[a['t']][:,[2,1,6]],a['p'][0]);eq(z,a['bids'][0])
    for c in range(4):
        ix=np.where(a['cases'][:,0]==c)[0]
        if not len(ix):continue
        j=ix[0];_,b,l=a['cases'][j]
        pair=inp[2][b,2*l:2*l+2];site=(2*pair[0]+2)%n
        for y in range(4):
            state=log[b].copy();w=r[b].copy()
            if y%2:w[pair]=w[pair[::-1]]*z[b,l,:2]
            for t in range(32):
                data=x[(b+1+t)*64:(b+2+t)*64+1]
                state,e=step(state,w,data,y<2)
                eq((e**2).sum(0),a['fork'][j,y,t])
                if t==31:eq(data[-1,site]-e[-1,site],a['probe'][j,-1,y+2])
def verify():
    z=json.loads((BASE/'summary.json').read_text())
    for off,n in enumerate((16,48)):
        effect=[];scores=[]
        for i in range(off,24,2):
            a=load(i);e=cuts(n)
            b=np.concatenate([np.arange(h-32,h) for h in e[1::2]])
            ix=[s for s in range(2,n,4) if s!=6]
            scores.append(a['loss'][:,b][:,:,ix].sum(1).mean(1)/(3*2047))
            t=a['cases'][:,0];w=a['counts']/np.maximum(np.bincount(t,minlength=4),1)
            weight=w[t]/sum(a['counts'])*1000
            weight[t==1]*=-1;weight[(t==0)|(t==3)]=0
            d=weight@a['fork'][:,:,-8:].mean((2,3))/64
            effect.append([d[0]-d[1],d[2]-d[3],d[0]-d[1]-d[2]+d[3]])
        eq(np.mean(scores,0),z[f'{n}-Far-late']['mse'])
        ix=np.random.default_rng(912).integers(12,size=(20000,12))
        for v,d in zip(np.array(effect).T,z[f'{n}-branch']['All']['late']):
            eq(v,d['values'])
            eq(np.percentile(v[ix].mean(1),[2.5,97.5]),[d['lo'],d['hi']])
if __name__=='__main__':
    inspect(0);inspect(1);verify()
    print('Independent rollouts, bid signs, rotation updates, fork controls, scores and reweighting verified')
