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
    b,q,l,comp,desc=prepare(s,k,d)
    for key in l:eq(r[key],l[key])
    eq(q0,q)
    true,x,pay,e,j=sensing(s,k,b,l)
    eq(digest(x,q,b["opts"],b["cue"],comp),r['input_sha'])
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
    _,_,u,sens,_=prior.sensor(s,k,d)
    cuts=r['cuts'];lo=np.r_[0,cuts[:-1]]
    a0=prior.key(u,sens,np.maximum(lo,cuts-64),cuts)
    eq(a0,comp)
    keys=prior.key(u,sens,lo,cuts)
    orig,rev,reply,win,states=desc
    eq(digest(orig,rev,states),r['code_sha'])
    eq(r['best'],orig[:3].argmax(2));eq(r['revised'],rev[:3].argmax(2))
    eq(r['overlap'],np.einsum('mti,mti->mt',orig[:3],rev[:3]))
    eq(win,r['winners']);eq(reply,r['reply'])
    times=np.arange(12,T+1,12)
    ci=np.searchsorted(np.r_[cuts,T+500],times)
    ready=np.r_[cuts,T+500][ci]+20
    eq(reply,np.where(ready-times>96,-1,ci))
    assert np.all(ready[reply>=0]<=((np.arange(N)[reply>=0]//64)+2)*768)
    full=q.copy();idx=reply>=0
    full[idx]=a0[reply[idx]]
    eq(orig[4],q);eq(rev[4],full);eq(orig[5],q);eq(orig[6],q)
    eq(orig[7],np.where((r['win']>0)[:,None],keys[r['win']-1],q))
    eq(orig[8],np.tile(np.eye(36)[0],(N,1)));eq(orig[9],np.eye(36)[r['family']])
    eq(rev[5:],orig[5:]);eq(orig[3],orig[0]);eq(rev[3],orig[0])
    p=np.random.default_rng([85,s,k]).standard_normal((36,6))
    fixed=np.array([np.outer(v,v)/np.dot(v,v) for v in p])
    means=np.stack([fixed,fixed]);mem=means.copy()
    def score(input,banks):
        v=np.maximum(0,np.einsum('tj,mij->mti',input,banks.reshape(3,36,36)))**8
        return v/np.maximum(np.sqrt(np.sum(v*v,axis=2,keepdims=True)),1.e-100)
    j=0
    for i,state in enumerate(states):
        stop=np.searchsorted(cuts,768*i-19)
        for z in a0[j:stop]:
            for m in range(2):
                h=np.sum(mem[m]*z.reshape(6,6),axis=(1,2)).argmax()
                assert h==win[j,m]
                v=means[m,h]=(19*means[m,h]+z.reshape(6,6))/20
                if m==0:
                    w=np.linalg.eigh(v+v.T)[1][:,-1]
                    mem[m,h]=np.outer(w,w)
                else:mem[m,h]=v/np.linalg.norm(v)
            j+=1
        eq(mem.reshape(2,36,36),state)
        bank=np.concatenate([mem,fixed[None]])
        sl=slice(i*64,(i+1)*64)
        eq(score(q[sl],bank),orig[:3,sl]);eq(score(full[sl],bank),rev[:3,sl])
    assert j==len(win)
    return a,r,q,x,desc
def audit(s,k,d):
    a,r,q,x,desc=inputs(s,k,d);wts=[];examples={}
    for h,cond in enumerate(('Linked','Private')):
        rerun,weights,(pred,beta)=simulate(desc,a['cue'],r['mem'],r['sim'],a['opts'],r['reward'],x[h],r['explore'],r['draw'],True)
        for nm in ('choice','port','pred'):assert np.array_equal(r[nm][h],rerun[nm])
        wts.append(weights)
        # Verify unchanged Dual by calling the previous implementation on the same inputs.
        before=previous.simulate(q,a['cue'],r['mem'],r['sim'],a['opts'],r['reward'],x[h],r['truth'][h],r['explore'],r['draw'])
        for nm in ('port','choice','pred'):eq(before[nm][0],rerun[nm][6])
        fast=np.zeros((10,7,7));high=np.zeros((10,289,289));ports=np.zeros((10,4,37,37))
        pending=None
        for b,row in enumerate(weights):
            f,u,p=np.split(row,[6,294],axis=1)
            p=p.reshape(10,4,36)
            for g,w in [(fast,f),(high,u),(ports,p)]:validate(g,w)
            sl=slice(64*b,64*b+64);tick=np.arange(N)[sl];i=np.arange(64);ms=np.arange(10)[:,None]
            opt=a['opts'][sl];cue=a['cue'][sl];mem=r['mem'][sl];sim=r['sim'][sl]
            lag=desc[0][0,tick-64] if b else np.zeros((B,36))
            code=np.concatenate([desc[0][:,sl],desc[0][:1,sl],lag[None]])
            rows=list(range(10))+[0,0]
            slopes=np.einsum('mbi,mji->mbj',code,p[rows])
            eq(slopes,beta[:,sl])
            pick=np.where(r['explore'][sl],r['draw'][sl],abs(slopes).argmax(2))
            eq(pick,rerun['port'][:,sl])
            dot=lambda v:(opt@v[...,None])[...,0]
            local=dot(cue);m=dot(mem)
            features=np.zeros((12,64,8,6));features[:,:,:,0]=local
            features[:,:,:,1:4]=np.stack([m,m*sim[:,None],m*sim[:,None]**2],-1)
            features[10,:,:,1:4]=0
            features[...,4]=np.einsum('mbi,mij,baj->mba',code,u[rows].reshape(12,36,8),opt)
            allx=(x[h,sl]@opt.transpose(0,2,1))
            v=allx[i,pick]
            features[...,5]=v*slopes[np.arange(12)[:,None],i,pick,None]
            score=np.einsum('mbai,mi->mba',features,f[rows])
            base=features[0,:,:,:5]@f[0,:5]
            force=base[:,None]+allx*slopes[0,:,:,None]*f[0,5]
            scores=np.concatenate([score,force.transpose(1,0,2)])
            eq(scores,pred[:,sl]);eq(scores.max(2),rerun['pred'][:,sl])
            assert np.array_equal(scores.argmax(2),rerun['choice'][:,sl])
            j=rerun['choice'][:10,sl];y=r['reward'][tick,j]
            actual=features[ms,i,j];fast*=.8;ports*=.98;high*=.98
            def add(g,phi,tgt):
                z=np.column_stack([phi,tgt]);g+=z.T@z
            data=(desc[1][:,sl],opt[i,j],y,pick,v[ms,i,j],y-np.einsum('mbi,mi->mb',actual[:,:,:5],f[:,:5]))
            for n in range(10):
                add(fast[n],actual[n],y[n])
                src=data if n==6 else pending
                if src is None:continue
                z,act,reward,sel,read,res=(item[n] for item in src)
                add(high[n],np.einsum('bi,bj->bij',z,act).reshape(64,-1),reward)
                for c in range(4):
                    ok=sel==c
                    add(ports[n,c],z[ok]*read[ok,None],res[ok])
            pending=data
        actual=r['reward'][np.arange(N),rerun['choice']]
        gain=actual[0]-actual[3];rows=[]
        for window,fn in [('First',np.argmax),('First',np.argmin),('First',lambda z:np.argmin(abs(z-np.median(z)))),('Updated',np.argmax),('EarlyReturn',np.argmin)]:
            idx=np.flatnonzero(masks(r)[window]);t=int(idx[fn(gain[idx])])
            c=int(r['reply'][t]);end=int(r['cuts'][c]) if c>=0 else None
            rows.append(dict(t=t,lag=desc[0][0,t-64].tolist(),window=window,end=end,visit=int(r['visit'][t]),sim=r['sim'][t],q=q[t].tolist(),cue=a['cue'][t].tolist(),
                mem=r['mem'][t].tolist(),opt=a['opts'][t].tolist(),truth=r['truth'][h,t].tolist(),reading=x[h,t].tolist(),pay=r['reward'][t].tolist(),
                explore=bool(r['explore'][t]),port=rerun['port'][:,t].tolist(),choice=rerun['choice'][:,t].tolist(),pred=pred[:,t].tolist(),
                beta=beta[:,t].tolist(),issued=desc[0][:,t].tolist(),teach=desc[1][:,t].tolist()))
        examples[cond]=rows
    eq(digest(*wts),r['fit_sha'])
    (BASE/'examples'/f'{s}-{k}-{d}.json').write_text(json.dumps(examples,allow_nan=False))
    print('verified',s,k,d,flush=True)
if __name__=='__main__':audit(*job(int(sys.argv[1])))
