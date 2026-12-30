"""Reconstruct work, cuts and coordinates as in 077, then independently verify both horizons."""
from run import *
prior=base.prior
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
    r=read(s,k,d);a=world(s,k,d)
    u=np.empty_like(a['v']);wg=np.zeros((37,37));cg=np.zeros((2,5,5))
    h=np.vstack([np.zeros((2,2)),a['context']])
    for j,w in enumerate(r['ww']):
        g=slice(j*64,(j+1)*64);p=slice(j*768,(j+1)*768)
        check(wg,w.flatten());check(cg,r['cw'][j])
        inp=np.column_stack([h[1:-1],h[:-2]])[g]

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
    eq(end,r['ends'])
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
    eq(cur,r['cur']);eq(a['visit'][cur],r['visit'])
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
    eq(y,a['target'])
def evidence(s,k,d):
    a,r,u,y,q=sensor(s,k,d);r['seed']=s
    source(a,r,k,d)
    rng=np.random.default_rng([78,s,k]);f=k*3//4
    fam=rng.integers(f,size=len(a['end']))
    axis=unit(rng.normal(size=(f,6)))[fam]
    b=rng.normal(size=axis.shape)
    eq(axis,a['motor'][:,0]);eq(a['motor'][:,1],unit(b-(axis*b).sum(-1)[:,None]*axis))
    obj=a['ids'][r['cur']];eq(obj,r['obj']);eq(fam[obj],r['family'])
    for j,trait in enumerate([rng.normal(size=(f,8))[fam],rng.normal(size=(len(fam),8))]):
        eq((a['opts']@(trait[obj]+a['target'])[...,None])[...,0],r['pay'][j])
    e=cuts(u,y);eq(e,r['cuts'])
    left=np.r_[0,e[:-1]]
    keys=key(u,y,left,e)
    table=np.add.reduceat(a['payload'][:e[-1],2:],left,axis=0)/np.sqrt(e-left)[:,None]
    for i,now in enumerate(range(12,T+1,12)):
        b=np.searchsorted(e,now-19)
        start=max(b-k,np.searchsorted(e,now-104*k))
        scores=keys[start:b]@q[i]
        winner=start+scores.argmax()+1 if scores.size and scores.max()>=.65 else 0
        assert winner==r['win'][i]
    eq(np.vstack([np.zeros(8),table])[r['win']],r['mem'])
    eq((np.vstack([np.zeros(36),keys])[r['win']]*q).sum(1),r['sim'])
    c=q[:36].copy()
    eq(r['labels'][:36,:2],np.repeat(np.arange(36)[:,None],2,axis=1))
    eq(r['labels'][36:,1],(q[36:]@q[:36].T).argmax(1));eq(r['labels'][:,2],fam[obj])
    for i in range(36,N):
        j=np.argmin(((q[i]-c)**2).sum(1))
        assert j==r['labels'][i,0]==r['labels'][i,3]
        c[j]=unit(19*c[j]+q[i])
    return r,q,a

def learning(r,q,a,world_id):
    F,W,J,Y,O=[r[x][world_id] for x in ['fast','slow','choice','pred','reward']]
    # Check dense normal equations for all six including one-hot fits.
    G=np.zeros((6,289,289));H=np.zeros((8,6,6))
    for b in range(N//64):
        t=b*64;h=slice(t,t+64)
        check(H,F[b])
        eq(G[:,:288,:288]@W[b].reshape(6,288,1)+W[b].reshape(6,288,1),G[:,:288,288:])
        code=np.stack([q[h],*[np.eye(36)[r['labels'][h,j]] for j in range(3)],q[h],np.eye(36)[r['labels'][h,3]]])
        slow=code@W[b]
        delayed=np.zeros((2,B,8)) if b==0 else last@W[b,:2]
        last=code[:2]
        frozen=code[:2]@W[32,:2] if b>=32 else np.zeros_like(delayed)
        signals=np.concatenate([slow,np.zeros_like(delayed),delayed,frozen])
        coef=np.vstack([F[b],F[b,:2],F[32,:2] if b>=32 else np.zeros((2,5))])
        opts=a['opts'][h]
        m=r['mem'][h];sim=r['sim'][h]
        mon=np.stack([np.ones(B),sim,sim**2],1)
        gain=mon@coef[:,1:4].T;gain[:,[4,5,7]]=0
        target=coef[:,0,None,None]*a['cue'][h]+gain.T[...,None]*m+coef[:,4,None,None]*signals
        scores=np.einsum('mak,bmk->bma',opts,target)
        eq(scores.argmax(-1),J[h].T);eq(scores.max(-1),Y[h].T)
        payoff=r['pay'][world_id,h][np.arange(B),J[h].T];eq(payoff,O[h].T)
        act=opts[np.arange(B),J[h].T]
        x=np.zeros((8,B,5))
        x[:,:,0]=(act[:8]*a['cue'][h]).sum(-1)
        x[:,:,1:4]=(act[:8]*m).sum(-1)[...,None]*mon
        x[[4,5,7],:,1:4]=0
        x[:,:,4]=(act[:8]*signals[:8]).sum(-1)
        H=learn(H,x,payoff[:8])
        z=np.concatenate([(code[:,:,:,None]*act[:6,:,None,:]).reshape(6,B,288),payoff[:6,:,None]],-1)
        G=.98*G+transpose(z)@z

def audit(s,k,d):
    r,q,a=evidence(s,k,d)
    for v in range(2):learning(r,q,a,v)
    print('verified',s,k,d,flush=True)
if __name__=='__main__':audit(*job(int(sys.argv[1])))
