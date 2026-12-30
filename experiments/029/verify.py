"""Replay seeded runs. Audit causal fitting, fork isolation, sensor interventions and costs."""
import sys,json,importlib.util
import numpy as np
from run import BASE,SEEDS,METHODS,N,K,execute,learner,prior
from score import CELLS,score,load,summarize,aggregate
from pm8.stream import arrivals,code
import diagnose

spec=importlib.util.spec_from_file_location('previous',BASE.parent/'028'/'run.py')
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
same=np.testing.assert_array_equal
def close(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=tol)


def branch_check(a,s):
    t=a['times']
    x=a['x'][t]
    f=a['drive'][t]
    b=a['bounds']
    n=b[0]
    order=np.r_[np.arange(n),np.concatenate([np.arange(u,v) for u,v in zip(b,b[1:])][::-1])]
    new=np.r_[n,n+np.cumsum(np.diff(b)[::-1])].astype(np.int32)
    p,log=learner(s,x[order],f[order],new)
    causal=[0,1,2,3,4,5,6,7,9]
    same(p[:,causal].astype('f'),a['content'][order][:,causal])
    same(log.astype('f'),a['log'][order])
    y=x.copy()
    g=f.copy()
    for u,v,k in zip(b,b[1:],a['stop'][2*N:]):
        y[u:v][t[u:v]>=k]+=3
        g[u:v][t[u:v]>=k]-=2.5
    p,log=learner(s,y,g,b)
    same(p[a['query'][2*N:]][:,causal],a['forecast'][2*N:,causal])
    same(log[a['query'][2*N:]],a['state'][2*N:])
    ref,meta=previous.learner(s,x,b,np.zeros(len(t),np.int32))
    same(meta[:,2].astype('f'),a['log'][:,2])
    same(meta[:,7].astype('f'),a['log'][:,3])
    if a['case']=='reference':
        same(ref[:,3].astype('f'),a['content'][:,1])
        same(ref[:,8].astype('f'),a['content'][:,2])
    # Check gains with explicit weighted design matrices across the full address history.
    state=a['log'][:n]
    for i in range(1024,n,193):
        j=state[i,0]
        if not state[i,1]:continue
        q=np.flatnonzero(state[:i,0]==j)
        q=q[np.flatnonzero(state[q,1]==0)[-1]+1:]
        weights=.98**np.arange(len(q)-1,-1,-1)
        design=a['content'][q][:,[2,3]].astype(float)
        target=code(x[q+1]-x[q])/4
        gram=np.einsum('nkd,nld,n->kl',design,design,weights)
        rhs=np.einsum('nkd,nd,n->k',design,target,weights)
        coef=np.linalg.solve(gram+np.eye(2),rhs)
        close(np.clip(coef,-2,2),state[i,5:7],2e-5)
        beta=(weights[:,None]*f[q]*target).sum()/(1+(weights[:,None]*f[q]**2).sum())
        close(beta,state[i,4],2e-5)
        w=design[:,1]-design[:,0]
        opt=(weights[:,None]*w*(target-design[:,0])).sum()/(1+(weights[:,None]*w*w).sum())
        close(np.clip(opt,0,1),state[i,7],2e-5)


def check(s,cell):
    a=load(s,*cell)
    for k,v in execute(s,*cell).items():same(v,a[k])
    with np.load(diagnose.file(s,*cell)) as r:
        for k,v in diagnose.measure(a,s).items():same(r[k],v)
    b=a['bounds']
    t=a['times']
    x=a['x']
    n=a['starts'][2*N]
    d=x.shape[1]
    base=t[:b[0]]
    same(arrivals(x[:n]),base)
    assert np.isfinite(a['content']).all()
    ids=a['pairs']@np.array([8,1])
    test=ids[2*N:].reshape(-1,2,64)
    assert len(set(test[0,0]))==64
    same(test[:,:,:K],np.broadcast_to(test[0,0,:K],test[:,:,:K].shape))
    same(np.sort(test,axis=2),np.broadcast_to(np.arange(64),test.shape))
    same(np.bincount(ids[:2*N],minlength=64),48*np.isin(np.arange(64),test[0,0,K:]))
    sign=1 if cell[-1]=='AB' else -1
    same(a['m'][:2*N],sign*np.repeat([1,-1],N))
    same(a['m'][2*N:].reshape(-1,2,64),np.tile(sign*np.repeat([1,-1],64),(len(test),1)).reshape(-1,2,64))
    raw=prior.world(s,cell[0],'conflict',cell[-1])
    same(raw['x'][:n],x[:n]) if cell[1]=='reference' else None
    f=a['drive']
    if cell[1]=='driven':
        close(np.linalg.norm(f,axis=1),3)
        same(np.bincount(a['role'][2*N:2*N+K]),[6,4,6])
        for j in range(2*N,2*N+128):
            h=j+128
            lo,hi=a['starts'][j],a['stop'][j]
            first,last=a['starts'][h],a['stop'][h]
            same(x[lo:hi],x[first:last])
            same(f[hi-1],-f[last-1])
            expected=2*f[hi-1]*a['sign'][j]*(a['role'][j]!=0)
            close(x[hi]-x[last],expected)
            # Identical at the first arrival carrying the reversed drive. Spurious
            # detections later in that hold may already change the calibration.
            u,v=b[j-2*N:j-2*N+2]
            g,w=b[h-2*N:h-2*N+2]
            td=t[u:v][t[u:v]<hi]
            tr=t[g:w][t[g:w]<last]
            same(td-lo,tr-first)
            changed=np.flatnonzero((f[td]!=f[tr]).any(1))
            if len(changed):
                same(a['log'][u+changed[0],:10],a['log'][g+changed[0],:10])
            same(a['forecast'][j,3],a['forecast'][h,3])
    else:
        assert not f.any()
    end=a['stop']
    close(a['answer'],a['distant']+f[end-1]*a['sign'][:,None]*(a['role'][:,None]!=0))
    for j in range(2*N,len(end)):
        if j%(64)<K:continue
        i=(j-2*N)%128
        k=(N if i<64 else 2*N)-48+(i%64)-K
        same(x[a['starts'][j]:end[j]],x[a['starts'][k]:end[k]])
    idx=a['query']
    assert ((idx[2*N:]>=b[:-1]+1)&(idx[2*N:]<b[1:])).all()
    active=idx>=0
    state=a['state'][active]
    p=a['forecast'][active]
    close(p[:,2],state[:,10:10+d]+state[:,4:5]*state[:,12:12+d])
    close(p[:,0],state[:,5:6]*p[:,2]+state[:,6:7]*p[:,3])
    close(p[:,4],p[:,2]+state[:,7:8]*(p[:,3]-p[:,2]))
    close(p[:,5],p[:,1]-state[:,10:10+d])
    close(p[:,7],state[:,8:9]*p[:,2]+state[:,9:10]*p[:,3])
    tick=np.arange(n-1)
    index=np.searchsorted(base,tick,side='right')-1
    due=tick[(index>=1)&(tick+1-base[index]==base[index]-base[index-1])]
    same(due,a['due'])
    same(index[due],a['pos'])
    pred=np.repeat(x[:n-1,None],len(METHODS),axis=1)
    pred[due]+=a['content'][a['pos']]*a['gains'][due//128,:,None]
    errors=((pred-x[1:n,None])**2).sum((0,2))
    r=score(a)
    ok=np.isfinite(r['saved'][10])
    close(1-errors[ok]/errors[-1],r['saved'][10,ok])
    probes=np.arange(2*N,len(end)).reshape(-1,2,64)
    for i in (0,1):
        for win,offset in [(slice(None,K),2),(slice(K,None),5)]:
            z=probes[:,i,win].ravel()
            err=((x[end[z]-1,None]+a['forecast'][z]-x[end[z],None])**2).sum((0,2))
            close(1-err/err[-1],r['saved'][offset+i])
    for i in (4,7):same(r['saved'][i],np.minimum(*r['saved'][i-2:i]))
    if len(probes)==2:
        for k in range(3):
            z=probes[0,:,:K].ravel()
            z=z[a['role'][z]==k]
            diff=a['forecast'][z]-a['forecast'][z+128]
            truth=a['answer'][z]-a['answer'][z+128]
            ratio=((diff-truth[:,None])**2).sum((0,2))/(36*len(z))
            close(r['effect'][k],1-ratio if k else ratio)
    # Independently reconstruct all probe gains across the branch seam.
    for h in range(len(b)-1):
        lo,hi=b[h:h+2]
        start=a['starts'][2*N+h]
        stop=n+a['stop'][2*N+h]-start-1
        u=np.r_[base[-400:],t[lo:hi]-start+n]
        v=np.concatenate([a['content'][b[0]-400:b[0]],a['content'][lo:hi]])
        cutoff=stop//128*128
        ticks=np.arange(cutoff-1024,cutoff)
        q=u.searchsorted(ticks,side='right')-1
        assert q.min()>0
        val=v[q].astype(float)
        val[ticks+1-u[q]!=u[q]-u[q-1]]=0
        obs=np.vstack([x[cutoff-1024:min(n,cutoff+1)],x[start:start+max(0,cutoff-n+1)]])
        y=np.diff(obs,axis=0)
        fitted=(val*y[:,None]).sum((0,2))/((val**2).sum((0,2))+.001*y.size)
        fitted[6]=fitted[0]
        last=u.searchsorted(stop,side='right')-1
        close(a['probe_gain'][h],fitted*(stop+1-u[last]==u[last]-u[last-1]),1e-6)
    if s==SEEDS[0]:branch_check(a,s)


if __name__=='__main__':
    if len(sys.argv)>1:
        s=int(sys.argv[1])
        for cell in CELLS:check(s,cell)
    else:
        for k in ['runs','diagnostics']:assert len(list((BASE/k).glob('*.npz')))==160
        main=json.loads((BASE/'summary.json').read_text())
        diag=json.loads((BASE/'diagnostic.json').read_text())
        for cell in CELLS:
            key=' '.join(cell)
            assert main['results'][key]==summarize(*cell)
            assert diag[key]==diagnose.summarize(cell,main['results'][key])
        same(aggregate(main['results']),main['pooled'])
        print('Verified 160 runs, 30,720 continuations, calibration and aggregate decisions.')
