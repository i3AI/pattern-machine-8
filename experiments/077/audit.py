"""Independent checks of cuts, access, competition, controls and factual feedback."""
from run import *
from functools import lru_cache
from pm8.consequence import transpose
def eq(x,y,atol=2e-8):
    np.testing.assert_allclose(x,y,rtol=0,atol=atol)
def learn(g,x,y):
    a=np.concatenate([x,y[...,None]],-1)
    return g*.8+transpose(a)@a
def check(g,w):
    l=np.linalg.cholesky(g[...,:-1,:-1]+np.eye(g.shape[-1]-1))
    eq(np.linalg.solve(transpose(l),np.linalg.solve(l,g[...,:-1,-1:]))[...,0],w)
def fit(x,y):
    return np.linalg.inv(transpose(x)@x+np.eye(6))@(transpose(x)@y)
def cuts(u,y):
    def windows(x):return np.lib.stride_tricks.sliding_window_view(x,24,axis=0)[::4].swapaxes(1,2)
    a,b=windows(u),windows(y)
    def cost(sl):
        x=a[:,sl];z=b[:,sl];w=fit(x,z)
        return ((x@w-z)**2).sum((1,2))+(w*w).sum((1,2))
    gain=cost(slice(None))-cost(slice(12))-cost(slice(12,None))
    w=np.lib.stride_tricks.sliding_window_view(np.pad(gain,2,constant_values=-np.inf),5)
    return 12+4*np.flatnonzero(w.argmax(1)==2)
def key(u,y,lo,hi):
    j=np.arange(max(hi-lo));tick=lo[:,None]+j
    mask=tick<hi[:,None]
    x=u[tick%T]*mask[...,None];z=y[tick%T]*mask[...,None]
    w=fit(x,z)@fit(z,x);w=w.reshape(len(lo),36)
    return w/np.sqrt((w*w).sum(1,keepdims=True))
def sensor(s,k,d):
    r=read(s,k,d);a=draw(s,k,d)
    u=np.empty_like(a['v']);wg=np.zeros((37,37));cg=np.zeros((2,5,5))
    h=np.vstack([np.zeros((2,2)),a['context']])
    for j,w in enumerate(r['ww']):
        g=slice(j*64,(j+1)*64);p=slice(j*768,(j+1)*768)
        check(wg,w.flatten());check(cg,r['cw'][j])
        inp=np.column_stack([h[1:-1],h[:-2]])[g]
        eq(inp@r['cw'][j].T,r['forecast'][g])
        cg=learn(cg,np.broadcast_to(inp,(2,64,4)),a['context'][g].T)
        v,z=a['v'][p],a['z'][p]
        if j:
            slope=v@w;m=np.linalg.norm(slope,axis=1,keepdims=True)
            v0=slope/m;free=z-(v0*z).sum(1,keepdims=True)*v0
            u[p]=slope/np.maximum(.25,m*m)+np.sqrt(5)*free/np.linalg.norm(free,axis=1,keepdims=True)
        else:u[p]=z
        y=((u[p]@a['W'].T)*v).sum(1)+a['miss'][p]
        wg=learn(wg,(v[:,:,None]*u[p,None]).reshape(-1,36),y)
        eq(((1-y)**2).reshape(64,12).sum(1),r['work'][g]);eq((u[p]**2).reshape(64,-1).sum(1),r['energy'][g])
    t=np.searchsorted(a['end'],np.arange(T),side='right')
    act=(a['motor'][a['ids'][t]]@u[...,None])[...,0]
    a0=np.arange(T);change=(a0>=24576)&(a0<49152)
    sat=change^bool(d)
    act[sat]=1.5*np.tanh(act[sat])
    frames=np.where(change[:,None,None],a['test'][t],a['sensor'])
    y=(act[:,None,:]@frames)[:,0]+a['noise']
    hi=np.arange(12,T+1,12);query=key(u,y,np.maximum(0,hi-16),hi)
    return a,r,u,y,query
def source(a,r,k,d):
    end=a['end'];lo=np.r_[0,end[:-1]]
    eq(end,r['ends']);eq(a['ids'],r['ids'])
    assert np.all((end-lo>=16)&(end-lo<=36))
    live={};visits={}
    for i,who in enumerate(a['ids']):
        allowed=[j for j in range(max(0,i-4*k),i-3) if live[a['ids'][j]]==j]
        expected=-1
        if allowed and a['coin'][i]>=.5:
            p=np.exp(a['align'][allowed]*5)
            expected=allowed[np.searchsorted(np.cumsum(p/p.sum()),a['draws'][i])]
        assert expected==a['prev'][i]==live.get(who,-1)
        visits[who]=visits.get(who,0)+1
        assert visits[who]==a['visit'][i]
        live[who]=i
    cur=np.searchsorted(end,np.arange(12,T+1,12)-1,side='right');prev=a['prev'][cur]
    eq(cur,r['cur']);eq(prev,r['prev']);eq(a['visit'][cur],r['visit'])
    s=int(r['seed'])
    rng=np.random.default_rng([s,k,77])
    W=np.linalg.qr(rng.normal(size=(6,6)))[0];Q=np.linalg.qr(rng.normal(size=(2,2)))[0]
    eq(W,a['W']);eq(Q,a['Q'])
    direction=rng.choice([-1,1])*np.cumprod(np.where(rng.random(N)<.06,-1,1))
    angle=rng.uniform(0,np.pi*2)+np.cumsum(direction*.32+rng.normal(0,.04,N))
    ctx=np.stack([np.cos(angle),np.sin(angle)],-1)
    eq(a['context'],ctx+rng.normal(0,.08,ctx.shape))
    lens=rng.integers(16,37,size=T//16+1);eq(lens[:len(end)],end-lo)
    tags=rng.normal(size=(end[-1],2));agg=prior.unit(np.add.reduceat(tags,lo,axis=0))
    eq((agg*ctx[np.minimum(N,end//12)-1]).sum(1),a['align'])
    eq(rng.random(len(end)),a['coin']);eq(rng.random(len(end)),a['draws'])
    phi=rng.uniform(0,2*np.pi,(end[-1],1));rate=rng.random(phi.shape)
    t=np.arange(end[-1]);rot=phi+(rate*2-1)*np.arange(4)
    x=np.where((((t>=T//3)&(t<2*T//3))^bool(d))[:,None],np.sin(phi+(.5+3*rate)*np.arange(8)*np.pi/4),
               np.stack([np.cos(rot),np.sin(rot)],-1).reshape(-1,8))*np.sqrt(2)
    summed=np.pad(np.cumsum(x,axis=0),((1,0),(0,0)))
    value=(summed[end]-summed[lo])/np.sqrt(end-lo)[:,None];eq(value,a['value'])
    eq(np.concatenate([tags[:T]@Q,x[:T]],axis=1)+rng.normal(0,.08,(T,10)),a['payload'])
    cue=rng.normal(size=(N,8));hidden=rng.normal(size=(len(end),8))
    y=.5*cue+np.where((prev<0)[:,None],hidden[cur],value[prev])+rng.normal(0,.08,(N,8))
    eq(y,a['target']);eq((a['opts']@y[...,None])[...,0],r['pay'])
def audit(s,k,d,foreign):
    a,r,u,y,query=sensor(s,k,d);r['seed']=s
    source(a,r,k,d)
    cut=cuts(u,y);eq(cut,r['cuts'])
    tables=[]
    for j,hi in enumerate([cut,np.arange(26,T,26),a['end'][a['end']<=T]]):
        lo=np.r_[0,hi[:-1]]
        sums=np.add.reduceat(a['payload'],lo,axis=0)
        sums[-1]=a['payload'][lo[-1]:hi[-1]].sum(0)
        tag=sums[:,:2]/np.linalg.norm(sums[:,:2],axis=1,keepdims=True)
        x=sums[:,2:]/np.sqrt(hi-lo)[:,None]
        f=r['forecast'][hi//12-1]
        feat=np.column_stack([np.ones(len(f)),*[tag[:,i]*f[:,l] for i in range(2) for l in range(2)]])
        tab=np.pad(np.column_stack([hi,key(u,y,lo,hi),x,feat]),((1,0),(0,0)))
        tables.append(tab)
        m=np.searchsorted(hi,np.arange(12,T+1,12)-20,side='right')
        eq(np.where(np.diff(m,prepend=0),m,0),r['arrivals'][:,j])
    tables.insert(1,tables[0])
    pg=np.zeros((4,6,6));rg=np.zeros((8,5,5))
    for block in range(N//B):
        off=block*B;g=slice(off,off+B)
        pw=r['pw'][block];rw=r['rw'][block]
        check(rg,rw);check(pg[[0,2,3]],pw[[0,2,3]]);eq(pw[1],0)
        retrieved=[];similar=[];wins=[];designs=[]
        for j,tab in enumerate(tables):
            saved=r['slots'][g,j].astype(int)
            last=np.vstack([r['slots'][off-1,j] if off else np.zeros(k,int),saved[:-1]])
            incoming=r['arrivals'][g,[0,0,1,2][j]]
            pool=np.column_stack([last,incoming])
            pool=np.where(tab[pool,0]<np.arange(off+1,off+B+1)[:,None]*12-104*k,0,pool)
            pool.sort(1)
            val=tab[pool,:][:,:,45:]@pw[j]
            # Only the oldest three quarters plus one compete for eviction.
            ix=np.argmin(val[:,:k-k//4+1],1)
            ix=np.where(pool[:,0]==0,0,ix)
            eq(pool[np.arange(k+1)!=ix[:,None]].reshape(B,k),np.sort(saved,axis=1))
            for active in saved:assert np.all(np.diff(active[active>0])>0)
            rec=tab[saved];designs.append(rec[:,:,45:])
            assert np.all(rec[:,:,0]<=np.arange(off+1,off+B+1)[:,None]*12-20+(saved==0)*20)
            c=(rec[:,:,1:37]@query[g,:,None])[...,0]
            if j==3:c=np.equal(saved,r['prev'][g,None]+1).astype(float)
            c[saved==0]=-1
            i=np.where(c.max(1)<.65,-1,c.argmax(1));wins.append(i)
            retrieved.append(rec[np.arange(B),i,37:45]*(i>=0)[:,None]);similar.append(c.max(1)*(i>=0))
            if j==0:
                cf=(rec[:,:,1:37]@foreign[g,:,None])[...,0];cf[saved==0]=-1
                fwin=np.where(cf.max(1)<.65,-1,cf.argmax(1))
                fx=rec[np.arange(B),fwin,37:45]*(fwin>=0)[:,None]
        flag=r['prev'][g]>=0
        wins.extend([fwin,np.where(flag,wins[0],-1),wins[0],-np.ones(B,int)])
        similar.extend([cf.max(1)*(fwin>=0),similar[0]*flag,similar[0],np.zeros(B)])
        retrieved.extend([fx,retrieved[0]*flag[:,None],retrieved[0],np.zeros((B,8))])
        eq(np.array(wins).T,r['win'][g]);eq(np.array(similar).T,r['conf'][g])
        for j in range(10):
            i=j if j<8 else 0
            v=similar[i]
            w=rw[i] if j<8 else (r['rw'][32,0] if j==9 and block>=32 else np.zeros(4))
            gain=w[1]+v*w[2]+v*v*w[3]+float(j==6)
            pred=(a['opts'][g]@(a['cue'][g]*w[0]+retrieved[i]*gain[:,None])[...,None])[...,0]
            choice=pred.argmax(1);reward=r['pay'][g][np.arange(B),choice]
            eq(choice,r['choice'][g,j]);eq(pred.max(1),r['pred'][g,j]);eq(reward,r['reward'][g,j])
            if j>=8:continue
            opt=a['opts'][g][np.arange(B),choice]
            local=(opt*a['cue'][g]).sum(1);mem=(opt*retrieved[j]).sum(1)
            if j==6:reward=reward-mem;mem=mem*0
            rg[j]=learn(rg[j],np.column_stack([local,mem,mem*v,mem*v*v]),reward)
            if j<4:
                credit=(wins[j][:,None]==np.arange(k))*(2*(reward-local*w[0])*mem-mem*mem)[:,None]
                pg[j]=learn(pg[j],designs[j].reshape(-1,5),credit.ravel())
    print(s,k,d,'verified',flush=True)
    return query
if __name__=='__main__':
    k,d=job(int(sys.argv[1]));foreign=sensor(SEEDS[-1],k,d)[-1]
    for s in SEEDS:foreign=audit(s,k,d,foreign)
