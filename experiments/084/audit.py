"""Rebuild 078 experience and verify issued fits with independent normal equations."""
from score import *
main=sys.modules['run']
sys.modules['run']=old
try: prior=importlib.import_module('experiments.078.audit')
finally: sys.modules['run']=main
prior.read=read
eq=prior.eq
def validate(g,w):
    residual=(g[...,:-1,:-1]@w[...,None])[...,0]+w-g[...,:-1,-1]
    assert np.max(np.abs(residual))<1.e-7
def inputs(s,k,d):
    r,q0,a=prior.evidence(s,k,d)
    # For bitwise replay use the original computation order after independently verifying it.
    b,q,l=old.prepare(s,k,d)
    for key in l:eq(r[key],l[key])
    eq(q0,q)
    true,x,pay,e,j=sensing(s,k,b,l)
    eq(digest(x,q,b['opts'],b['cue']),r['input_sha'])
    rng=np.random.default_rng([s,k,84])
    for index,(n,addr) in enumerate([(k*3//4,r['family']),(len(a['end']),r['obj'])]):
        channel=rng.integers(0,4,n);sign=rng.choice([-1,1],n)
        eq(np.abs(true[index]).argmax(1),channel[addr]);eq(true[index].sum(1),.95*sign[addr])
        assert np.all(np.count_nonzero(true[index],axis=1)==1)
    z=rng.standard_normal((N,8));ns=rng.standard_normal((N,4,8))
    for h in range(2):
        for c in range(4):
            y=ns[:,c].copy();sel=true[h,:,c]!=0
            y[sel]=z[sel]*true[h,sel,c,None]+np.sqrt(.0975)*ns[sel,c]
            eq(y,x[h,:,c])
    eq(rng.uniform(size=N)<.25,e);eq(rng.integers(4,size=N),j)
    for key,val in [('reward',pay),('truth',true),('draw',j),('explore',e)]:eq(val,r[key])
    eq(pay,(a['opts']@(a['target']+a['trait'][0,r['obj']]+z)[...,None])[...,0])
    return a,r,q,x
def audit(s,k,d):
    a,r,q,x=inputs(s,k,d);wts=[];examples={}
    for h,cond in enumerate(('Linked','Private')):
        rerun=simulate(q,a['cue'],r['mem'],r['sim'],a['opts'],r['reward'],x[h],r['truth'][h],r['explore'],r['draw'])
        for name in ('choice','port','pred'):assert np.array_equal(r[name][h],rerun[name])
        weights=rerun['weights'];wts.append(weights)
        fast=np.zeros((6,7,7));high=np.zeros((6,289,289));ports=np.zeros((5,4,37,37));joint=np.zeros((437,437))
        hits=[];fore=[];slopes=[];allbids=[]
        for b,row in enumerate(weights):
            f,u,p,v=np.split(row,[36,1764,2484])
            f=f.reshape(6,6);u=u.reshape(6,288);p=p.reshape(5,4,36)
            for g,w in [(fast,f),(high,u),(ports,p),(joint,v)]:validate(g,w)
            t=64*b;tick=np.arange(t,t+64);i=np.arange(64)
            opt=a['opts'][tick];z=q[tick];cue=a['cue'][tick];mem=r['mem'][tick];sim=r['sim'][tick]
            slope=np.zeros((8,64,4))
            for m,idx in [(0,0),(1,1),(2,2),(4,3)]:slope[m]=z@p[idx].T
            slope[5]=r['truth'][h,tick];slope[6]=z@v[-144:].reshape(4,36).T
            slope[7]=slope[0]
            bid=abs(slope);bid[2]=z@p[4].T;bid[7]=abs(q[tick-64]@p[0].T) if b else 0
            pick=bid.argmax(2)
            e=r['explore'][tick]
            pick[:,e]=r['draw'][tick[e]]
            pick[1]=r['draw'][tick];pick[3]=-1;pick[5]=abs(slope[5]).argmax(-1)
            eq(pick,r['port'][h][:,tick])
            a0=(opt@cue[...,None])[...,0];a1=(opt@mem[...,None])[...,0]
            loc=np.stack([a0,a1,a1*sim[:,None],a1*(sim**2)[:,None]],-1)
            read=(x[h,tick]@opt.transpose(0,2,1))
            response=read[i,pick]
            beta=slope[np.arange(8)[:,None],i,pick]
            ax=np.einsum('ti,taj->taij',z,opt).reshape(B,8,288)
            slow=np.einsum('tai,mi->mta',ax,u)
            phi=np.empty((6,B,8,6));phi[...,:4]=loc;phi[4,:,:,1:4]=0
            phi[...,4]=slow;phi[...,5]=response[:6]*beta[:6,:,None]
            comp=np.einsum('mtai,mi->mta',phi,f)
            flat=loc@v[:4]+ax@v[4:292]+response[6]*beta[6,:,None]
            absent=phi[0,:,:,:5]@f[0,:5]
            other=absent[:,None]+f[0,5]*read*slope[0,:,:,None]
            rev=absent-phi[0,:,:,5]*f[0,5];silent=comp[0]-loc[:,:,1:]@f[0,1:4]
            scores=np.concatenate([comp,flat[None],other[i,pick[7]][None],rev[None],silent[None],other.transpose(1,0,2)])
            j=r['choice'][h][:,tick];eq(scores.max(2),r['pred'][h][:,tick])
            eq(scores[np.arange(14)[:,None],i,j],scores.max(2))
            assert np.array_equal(scores.argmax(2),j)
            y=r['reward'][tick,j[:7]]
            def add(g,x,target):
                z=np.column_stack([x,target]);g+=z.T@z
            fast*=.8;high*=.98;ports*=.98;joint*=.98
            for m in range(6):
                add(fast[m],phi[m,i,j[m]],y[m]);add(high[m],ax[i,j[m]],y[m])
            for l,m in enumerate([0,1,2,4,2]):
                features=z*response[m,i,j[m],None] if l<4 else z
                target=y[m]-phi[m,i,j[m],:5]@f[m,:5] if l<4 else y[m]
                for c in range(4):
                    ok=pick[m]==c
                    add(ports[l,c],features[ok],target[ok])
            sp=(np.eye(4)[pick[6],:,None]*z[:,None]*response[6,i,j[6],None,None]).reshape(64,144)
            add(joint,np.hstack([loc[i,j[6]],ax[i,j[6]],sp]),y[6])
            fore.append(scores);slopes.append(slope);allbids.append(bid)
        forecast=np.concatenate(fore,1);coeff=np.concatenate(slopes,1);bids=np.concatenate(allbids,1)
        actual=r['reward'][np.arange(N),r['choice'][h]]
        gain=actual[0]-actual[10:].mean(0)
        rows=[]
        for window,fn in [('First',np.argmax),('First',np.argmin),('First',lambda x:np.argmin(abs(x-np.median(x)))),('Updated',np.argmax),('EarlyReturn',np.argmin)]:
            idx=np.flatnonzero(masks(r)[window]);t=int(idx[fn(gain[idx])])
            rows.append(dict(t=t,mem=r["mem"][t].tolist(),opt=a["opts"][t].tolist(),window=window,visit=int(r['visit'][t]),sim=r['sim'][t],q=q[t].tolist(),cue=a['cue'][t].tolist(),
                truth=r['truth'][h,t].tolist(),reading=x[h,t].tolist(),pay=r['reward'][t].tolist(),explore=bool(r['explore'][t]),
                port=r['port'][h,:,t].tolist(),choice=r['choice'][h,:,t].tolist(),pred=forecast[:,t].tolist(),beta=coeff[:,t].tolist(),bid=bids[:,t].tolist()))
        examples[cond]=rows
    eq(digest(np.stack(wts)),r['fit_sha'])
    (BASE/'examples'/f'{s}-{k}-{d}.json').write_text(json.dumps(examples,allow_nan=False))
    print('verified',s,k,d,flush=True)
if __name__=='__main__':audit(*job(int(sys.argv[1])))
