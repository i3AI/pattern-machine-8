"""Replay with independent projection, fit, ranking and payout calculations."""
from run import *
def eq(x,y,tol=1e-8):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)
def update(g,x,y):
    joined=np.concatenate((x,y[...,None]),-1)
    return .8*g+joined.swapaxes(-2,-1)@joined
def check(g,w):
    L=np.linalg.cholesky(g[...,:-1,:-1]+np.eye(g.shape[-1]-1))
    coef=np.linalg.solve(L.swapaxes(-1,-2),np.linalg.solve(L,g[...,:-1,-1:]))
    eq(coef[...,0],w)
def encode(u,y):
    def fit(x,z):
        xt=x.swapaxes(-1,-2)
        return np.linalg.inv(xt@x+np.eye(6))@(xt@z)
    x=fit(u,y)@fit(y,u)
    x=x.reshape(*x.shape[:2],36)
    return x/np.linalg.norm(x,axis=2,keepdims=True)
def audit(s,n,d):
    r=read(s,n,d);a=draw(s,n,d)
    eq(a['W'].T@a['W'],np.eye(6))
    t=np.arange(B);k=n//4
    cg=np.zeros((2,5,5));pg=np.zeros((7,6,6));rg=pg.copy();wg=np.zeros((4,37,37))
    past=np.vstack([np.zeros((2,2)),a['context']])
    h=np.hstack([past[1:-1],past[:-2]])
    for b in range(48):
        g=slice(b*64,b*64+64);ids=a['requested'][g];ctx=a['context'][g]
        cw,pw,rw,ww=(r[z][b] for z in ('cw','pw','rw','ww'))
        check(cg,cw);check(pg,pw);check(rg,rw);check(wg,ww.reshape(4,36))
        q=block(s,n,d,b,a);v=q['v'];z=q['z']
        assert q['query']==bool(d) and q['sat']==(bool(d)^(16<=b<32))
        eq(q['m'][:,-1],q['m'][t,ids])
        if b<16 or b>=32:eq(q['sensor'][:,-1],q['sensor'][t,ids])
        sim=[None]*5
        for j in range(4):
            slope=v@ww[j]
            if b:
                unit=slope/np.linalg.norm(slope,axis=-1,keepdims=True)
                base=slope/np.maximum(.25,np.linalg.norm(slope,axis=-1,keepdims=True)**2)
                direction=z if j==2 else z-unit*(z*unit).sum(-1,keepdims=True)
                extra=np.sqrt(5)*direction/np.linalg.norm(direction,axis=-1,keepdims=True)
                if j!=2: eq((extra*slope).sum(-1),0)
                if j==3:
                    extra[~a['repeat'][g]]=0
                    extra[:,:,0]=0
                u=base if j==0 else base+extra
            else:u=z
            y=(v*(u@a['W'].T)).sum(-1)+q['miss']
            eq(((1-y)**2).sum((1,2)),r['work'][g,j])
            eq((u*u).sum((1,2,3)),r['energy'][g,j])
            x=(u[...,None,:]*v[...,None]).reshape(-1,36)
            wg[j]=update(wg[j],x,y.ravel())
            for broken in ([False,True] if j==1 else [False]):
                m=q['m'].copy()
                if broken:m[:,-1]=q['foreign']
                e=u@m.swapaxes(-1,-2)
                if q['sat']:e[:,:-1]=1.5*np.tanh(e[:,:-1])
                if d:e[:,-1]=1.5*np.tanh(e[:,-1])
                obs=e@q['sensor']+q['noise']
                code=encode(u,obs)
                sim[4 if broken else j]=(code[:,:-1]*code[:,-1:]).sum(2)
        eq(np.stack(sim,axis=1),r['sim'][g],5e-8)
        f=h[g]@cw.T;eq(f,r['forecast'][g])
        feat=np.stack([np.ones((B,n))]+[a['tag'][g,:,i]*f[:,l,None] for i in range(2) for l in range(2)],2)
        cg=update(cg,np.broadcast_to(h[g],(2,B,4)),ctx.T)
        payoff=(a['commands'][g]@a['y'][g,:,None])[...,0]
        wins=[];vals=[];info=[]
        for j,m in enumerate([0,1,2,3,4,1,0]):
            score=feat@pw[j] if j!=5 else np.zeros((B,n))
            reserved=a['ties'][g]>=n-k//4
            score[reserved]=np.inf
            cut=np.partition(score,n-k,axis=1)[:,n-k]
            yes=score>cut[:,None]
            tied=score==cut[:,None]
            rank=np.argsort(np.argsort(np.where(tied,a['ties'][g],-1)))
            ok=yes|(tied&(rank>=(n-k+yes.sum(1))[:,None]))
            eq(ok,r['keep'][g,j])
            masked=np.where(ok,sim[m],-np.inf)
            w=np.where(masked.max(1)<.65,-1,masked.argmax(1))
            if j==6:w=np.where(ok[t,ids],ids,-1)
            eq(w,r['win'][g,j]);wins.append(w)
            vals.append(a['x'][g][t,w]*(w>=0)[:,None]);info.append(feat[t,w])
        for j in range(9):
            i=3 if j==8 else j
            if j==7 or (j==8 and b<16):scores=np.zeros((B,8))
            else:
                gain=info[i]@(rw[i] if j<7 else r['rw'][16,3])
                scores=(a['commands'][g]@vals[i][...,None])[...,0]*gain[:,None]
            c=scores.argmax(1);p=payoff[t,c]
            eq(c,r['choice'][g,j]);eq(p,r['reward'][g,j]);eq(scores.max(1),r['pred'][g,j])
            if j>=7:continue
            x=(a['commands'][g][t,c]*vals[j]).sum(-1)
            rg[j]=update(rg[j],info[j]*x[:,None],p)
            mask=r['keep'][g,j]
            targets=(wins[j][:,None]==np.arange(n))*(2*p*x-x*x)[:,None]
            pg[j]=update(pg[j],feat[mask],targets[mask])
    print(s,n,d,'verified',flush=True)
if __name__=='__main__':audit(*job(int(sys.argv[1])))
