from score import *
def same(a,b,tol=2e-9):np.testing.assert_allclose(a,b,atol=tol,rtol=0)
def simulate(op,state,x):
    # Independent rollout with explicit scalar times and matrix multiplication.
    w=op[:,:,:162].reshape(len(op),16,2,9,9)
    h=state.copy()
    out=[]
    for v in x:
        u=np.concatenate([np.broadcast_to(v,(len(w),16))[:,:,None],np.roll(h[:,:,1:],1,1)],axis=2)
        mat=w[:,np.arange(16),np.greater_equal(v,0).astype(int)]
        h=(mat@u[...,None])[...,0]
        out.append(h[:,:,0]*op[:,:,162]+op[:,:,163])
    return np.stack(out,axis=1),h
def inspect(i):
    k,o=divmod(i,2);r=load(i);f=read(i)
    x=world(k,o)[0];a=x[A:E+1];bank=r['bank'];n=len(bank)
    # Recompute diagnostic decisions at the opening block against the original C++ path.
    val=f['score'][0,:,0]
    same(np.maximum(0,val.max(0)),r['pick'][0,576,:,1])
    same(np.where(val.max(0)>np.log(128),r['dates'][val.argmax(0)],-1),r['pick'][0,576,:,0])
    ar=np.arange(16)
    h=np.tile(r['h'],(5,1,1));idx=np.full((5,16),n-1)
    for j in range(8):
        p,h=simulate(bank[idx,ar],h,a[j*64:j*64+64])
        same(p[:,:,0],f['p'][:5,j*64:j*64+64]);idx=f['choice'][j]
    sites=[[],[11],[14],[11,14],[10],[15],[10,15]]
    ops=bank[idx,ar]
    t=[ops[0].copy() for _ in sites[1:]]
    for q,ss in zip(t,sites[1:]):q[ss]=bank[-1,ss]
    p,_=simulate(np.concatenate([ops,t]),np.concatenate([h,np.tile(h[:1],(6,1,1))]),a[512:-2])
    same(p[:,:,0],f['p'][[0,1,2,3,4,6,7,8,9,10,11],512:-1])
    y=a[1:-1,0]
    u=bank[-1].copy();u[[11,14]]=bank[f['pair'],[11,14]]
    p,_=simulate(np.concatenate([bank,u[None]]),np.tile(r['h'],(n+1,1,1)),a[:-2])
    same(p[:-1,:,0],f['whole'][:,:-1])
    same(p[-1,512:,0],f['p'][12,512:-1])
    same(((p[-1,:512,0]-y[:512])**2).mean(),f['search'].min())
    # Exhaustively replay pair selection for two histories.
    if i<2:
        ops=np.tile(bank[-1],(n*n,1,1))
        ops[:,11]=np.repeat(bank[:,11],n,0);ops[:,14]=np.tile(bank[:,14],(n,1))
        pop,_=simulate(ops,np.tile(r['h'],(n*n,1,1)),a[:512])
        same(((pop[:,:,0]-y[:512])**2).mean(1),f['search'])
    # Explicit single-change costs for all 64 origins at one cue, scored by rolling to the block end.
    if i<2:
        q=bank[:,:,:162].reshape(n,16,2,9,9)
        orig=bank[-1]
        h=r['h'].copy();live=[];v=[]
        for t in range(64):
            u=np.roll(h,1,axis=0);u[:,0]=a[t]
            h=(q[-1,ar,(a[t]>=0).astype(int)]@u[...,None])[...,0]
            live.append((u,h));v.append(h[:,0]*orig[:,162]+orig[:,163])
        err=(np.array(v)-a[1:65])**2
        for site in [0,11,14]:
            cost=np.zeros(n-1)
            for t in range(64):
                m=site
                hh=q[:-1,m,int(a[t,m]>=0)]@live[t][0][m]
                for tick in range(t,64):
                    if tick>t:
                        m=(m+1)%16
                        hh[:,0]=a[tick,m]
                        hh=hh@q[-1,m,int(a[tick,m]>=0)].T
                    op=bank[:-1,m] if tick==t else orig[m]
                    error=(op[...,162]*hh[:,0]+op[...,163]-a[tick+1,m])**2
                    cost+=(err[tick,m]-error)/2
            same(cost,f['score'][0,:,0,site])
def verify():
    z=json.loads((BASE/'summary.json').read_text())
    mix=json.loads((BASE/'mixture.json').read_text())
    draws=np.random.default_rng(898).choice(24,(20000,24),replace=True)
    def checkstat(v,s):
        a=v.reshape(-1,2).mean(1)
        same(a,s['values']);same(a.mean(),s['mean'])
        same(np.percentile(a[draws].mean(1),[2.5,97.5]),[s['lo'],s['hi']])
    errors={key:[] for key in ['all','inner','third','one','early','late','allLive','oneOld','twoOld','threeOld','return','returnEarly','short']}
    corr=[]
    for i in range(48):
        a=load(i);f=read(i)
        x=world(*divmod(i,2))[0]
        t=A+np.arange(512,2047)
        y=x[t+1,0]
        choose=x[t-2,14]==-1
        sign=x[t-5,11]==-1
        xx=x[t-8,8];yy=x[t-7,9];zz=x[t-3,13]
        resid=np.where(choose,np.where(sign,xx-.5*yy,yy-.5*xx),zz*.5)*a['pol'][0]
        p=f['p'][:,512:2047]
        corr.append(p@resid/len(resid))
        for key,b in [('all',slice(None)),('inner',choose),('third',~choose)]:
            errors[key].append(((p[:,b]-y[b])**2).mean(1))
        for key,l,r,s in [('one',576,577,0),('early',577,584,0),('late',584,608,0),('allLive',576,608,0),('short',576,608,6),('return',608,640,0),('returnEarly',609,616,0),('oneOld',160,192,0),('twoOld',352,384,0),('threeOld',544,576,0)]:
            m=a['loss'][:,l:r,s].sum(1)/(64*(r-l)-int(r in CUT))
            if l>=576 and r<=608 and s==0:
                sl=slice((l-576)*64,min(2047,(r-576)*64))
                same(m,((a['far'][:,sl]-x[A+1:E+1,0][sl])**2).mean(1))
            errors[key].append(m)
        wh=f['whole'].T;train=x[A+1:A+513,0]
        d=a['dates']
        pick=[np.flatnonzero(d//192==j)[-1] for j in range(4)]
        def mse(arr):
            X=np.column_stack([np.ones(2048),arr])
            b=np.linalg.pinv(X[:512])@train
            return ((X[512:-1]@b-y)**2).mean()
        same([mse(wh),mse(wh[:,pick])],mix['loss'][i][1:3])
    for key,value in errors.items():
        m=np.stack(value)
        same(m.mean(0),z[key]['mse'])
        for j,col in enumerate(m.T):
            checkstat(col-m[:,0],z[key]['diff'][j]);checkstat(1-col,z[key]['zero'][j])
    for j,col in enumerate(np.array(corr).T):checkstat(col,z['residual'][j])
    m=np.stack(errors['all'])
    for j in range(3):checkstat(m[:,6+j]-m[:,9+j],z['matched'][j])
    print('Independent outcome, scoring, fit and interval calculations passed')
if __name__=='__main__':
    for i in [0,1,2,3,14,21,34,47]:inspect(i)
    verify()
