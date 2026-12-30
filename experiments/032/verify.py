"""Independent temporal ledgers and batched matrix reconstruction."""
import json
import numpy as np
from run import BASE,B,N,SEEDS,WORLDS,CELLS,WINDOWS,METHODS,load,execute,world,predict,signals
from score import combine,summary,measure

same=np.testing.assert_array_equal
def close(a,b,tol=1e-9):
    np.testing.assert_allclose(a,b,atol=tol,rtol=tol)


def ledger(indices,loss,norm):
    # An event at t is incorporated only for predictions at t+1 and later.
    n=np.searchsorted(indices,np.arange(N),side='left')
    def window(a):
        z=np.r_[0.,np.cumsum(a,dtype=float)]
        return z[n]-z[np.maximum(n-64,0)]
    base=window(norm)
    values=np.full(N,-1e6)
    ok=(n>=16)&(base>1e-8)
    values[ok]=1-window(loss)[ok]/base[ok]
    return values


def check_scores(a):
    x=a['samples'][:,0].astype(float)*.3
    side,k,probe=a['schedule'].T
    change=np.flatnonzero(np.diff(side))
    estimate,echo=a['probes'].astype(float).transpose(1,0,2)
    quality=np.zeros((N,2,4))
    val=np.zeros((N,2,4))
    cycle=val.copy()
    direct=np.zeros((N,2))
    seen=np.zeros((2,4),int)
    squared=lambda x:np.einsum('ij,ij->i',x,x)
    for i in range(2):
        events=change[side[change]==i]
        direct[:,i]=ledger(events+1,squared(a['pred'][events,5]-x[events+1]),squared(x[events+1]))
        for j in range(4):
            ix=np.flatnonzero((side==i)&(k==j))
            seen[i,j]=ix[0]
            quality[:,i,j]=ledger(ix,*a['edge_loss'][ix].T)
    for i in range(2):
        for j in range(4):
            ix=change[(probe[change]==j)&(side[change]==i)&(change>seen[:,j].max())]
            val[:,i,j]=ledger(ix+1,squared(estimate[ix]-x[ix+1]),squared(x[ix+1]))
            cycle[:,i,j]=ledger(ix+1,squared(echo[ix]-x[ix]),squared(x[ix]))
    ticks=np.arange(N)
    scoring=np.column_stack([val[ticks,side],cycle[ticks,side],quality.min(1),direct[ticks,side]])
    close(scoring,a['scores'],2e-6)
    for col,offset,limit in [(0,0,.05),(1,4,.05),(2,8,.05),(3,0,-1e6)]:
        z=scoring[:,offset:offset+4]
        winner=np.where(z.max(1)>limit,z.argmax(1),-1)
        diff=np.flatnonzero(winner!=a['choice'][:,col])
        if len(diff):
            # Equal histories with sub-float32 differences are checked by exact native replay.
            for t in diff:
                chosen=a['choice'][t,col]
                value=limit if chosen==-1 else z[t,chosen]
                best=limit if winner[t]==-1 else z[t].max()
                assert abs(value-best)<1e-6,(t,col,value,best)
    locked=val[B].argmax(1)
    locked[val[B].max(1)<=.05]=-1
    same(locked[side[B:]],a['choice'][B:,4])
    same(a['choice'][:B,4],a['choice'][:B,0])
    same(a['pred'][:B,7],a['pred'][:B,0])
    same(a['pred'][a['choice'][:,0]<0,0],0.)
    same(a['pred'][:,10],0.)


def check_seed(s,cell,a,row):
    initial=world(s,*cell)
    for field,v in execute(initial).items():same(a[field],v)
    side,k,_=a['schedule'].T
    same(np.sort((4*side+k).reshape(-1,8),axis=1),np.tile(np.arange(8),(N//8,1)))
    assert np.isfinite(a['scores']).all() and np.isfinite(a['pred']).all()
    check_scores(a)
    if s==SEEDS[0]:
        # Remove the privileged address and overwrite future observations.
        independent=predict(a['schedule'],a['samples'],np.full_like(a['known'],-1))
        for key in independent:
            if key=='pred':same(np.delete(independent[key],9,1),np.delete(a[key],9,1))
            else:same(independent[key],a[key])
        changed=a['samples'].copy()
        changed[B,1]*=-1
        changed[B+1:]*=-1
        r=predict(a['schedule'],changed,a['known'])
        for key in ['pred','choice','scores','probes']:same(r[key][:B+1],a[key][:B+1])
        # Perturb the revealed outcome, keeping inputs to all previous forecasts intact.
        changed[B,0]*=-1
        r=predict(a['schedule'],changed,a['known'])
        same(r['pred'][:B],a['pred'][:B])
        same(r['choice'][:B+1],a['choice'][:B+1])
    changes=np.r_[side[1:]!=side[:-1],False]
    x=.3*a['samples'][:,0].astype(float)
    for label,(lo,hi) in WINDOWS.items():
        for key,y,mask in [('saved',a['target'].astype(float)*.3,np.ones(N,bool)),
                           ('next',np.roll(x,-1,axis=0),changes)]:
            results=[]
            for d in [0,1]:
                pick=(side==d)&mask
                pick[:lo]=False;pick[hi:]=False
                err=((a['pred'][pick]-y[pick,None])**2).sum(axis=(0,2))
                results.append(1-err/(y[pick]**2).sum())
            close(np.vstack([*results,np.minimum(*results)]),row[label][key])
        assert row[label]['resolved']==changes[lo:hi].sum()


def independent(records):
    # Reproduce every tick of all 120 lifetimes without calling the native implementation.
    n=len(records)
    rows=np.arange(n)
    def stack(name):return np.stack([a[name] for a in records])
    train=stack('samples').astype(float)*.3
    schedule=stack('schedule')
    known=stack('known')
    choice=stack('choice')
    scores=stack('scores')[:,:,12]
    target=stack('pred')
    probes=stack('probes')
    states=stack('state')
    losses=stack('edge_loss')
    have=np.zeros((n,2,4),bool)
    bank=np.zeros((n,2,4,3,3))
    frozen=bank.copy()
    short=np.zeros((n,2,3,3))
    def mul(w,x):
        return np.einsum('...ij,...j->...i',w,x).clip(-2.1,2.1)
    def digit(x):return np.rint(x/.3).clip(-7,7)*.3
    def outer(u,v):
        return u[:,:,None]*v[:,None,:]/(1+(v*v).sum(1))[:,None,None]
    def route(table,ids):
        return np.where((ids>=0)[:,None],table[rows,ids],0.)
    prev=np.zeros(n,int)
    maxerr=0.
    for t in range(N+1):
        if t%1024==0:
            close(np.column_stack([bank.reshape(n,-1),short.reshape(n,-1)]),states[:,t//1024],1e-8)
        if t==B:frozen=bank.copy()
        if t==N:break
        side,k,probe=schedule[:,t].T
        x,b=train[:,t].transpose(1,0,2)
        left=bank[rows,side]
        right=bank[rows,1-side]
        z=digit(mul(left,x[:,None]))
        seen=have.all(axis=1)
        paths=mul(right.swapaxes(-2,-1),z)*seen[:,:,None]
        total=paths.sum(1)/np.maximum(1,seen.sum(1))[:,None]
        direct=mul(short[rows,side],x)
        check,echo,link,force,locked=choice[:,t].T
        old=mul(frozen[rows,1-side].swapaxes(-2,-1),z) if t>=B else paths
        values=np.stack([route(paths,j) for j in [check,echo,link,force]]+
                        [total,direct,direct*(scores[:,t]>.05)[:,None],route(old,check),
                         route(paths,locked),route(paths,known[:,t]),np.zeros_like(x)],axis=1)
        estimate=route(paths,probe)
        returned=mul(left[rows,probe].swapaxes(-2,-1),digit(mul(right[rows,probe],digit(estimate))))
        pred_error=float(np.max(abs(values-target[:,t])))
        probe_error=float(np.max(abs(np.stack([estimate,returned],axis=1)-probes[:,t])))
        maxerr=max(maxerr,pred_error,probe_error)
        assert maxerr<2e-6,(t,maxerr)
        if t:
            source=train[:,t-1,0]
            previous=short[rows,prev]
            err=x-mul(previous,source)
            short[rows,prev]=(previous+.16*outer(err,source)*(prev!=side)[:,None,None]).clip(-2,2)
        prev=side
        matrix=bank[rows,side,k]
        f=b-mul(matrix,x)
        g=x-mul(matrix.transpose(0,2,1),b)
        raw=np.column_stack([(f*f+g*g).sum(1),(x*x+b*b).sum(1)])
        assert abs(raw-losses[:,t]).max()<1e-7
        bank[rows,side,k]=(matrix+.08*(outer(f,x)+outer(g,b).transpose(0,2,1))).clip(-2,2)
        have[rows,side,k]=True
    print('Worst absolute prediction discrepancy',maxerr)


if __name__=='__main__':
    result=json.loads((BASE/'summary.json').read_text())
    records=[]
    rebuilt={}
    for cell in CELLS:
        name=' '.join(cell)
        rows=[]
        for s,row in zip(SEEDS,result[name]['rows'],strict=True):
            a=load(s,*cell)
            check_seed(s,cell,a,row)
            if cell[1]!='Connected':
                original=load(s,cell[0],'Connected')
                for field in ['schedule','ports','mix']:same(original[field],a[field])
                if cell[1]=='Permuted':
                    same(np.sort(a['order'].reshape(3,B),axis=1).ravel(),np.arange(N))
                    def both(v):
                        return np.where(v['schedule'][:,0,None,None]==0,
                            np.stack([v['samples'][:,0],v['target']],1),
                            np.stack([v['target'],v['samples'][:,0]],1))
                    same(both(a),both(original)[a['order']])
                else:
                    same(a['known'],-1)
                    left=a['schedule'][:,0]==0
                    same(a['samples'][left],original['samples'][left])
                    same(a['target'][~left],original['target'][~left])
            rows.append(measure(a))
            records.append(a)
        rebuilt[name]=summary(rows,cell[1])
        scores=np.array([v['All']['saved'][2] for v in rows])
        draw=np.random.default_rng(832).choice(20,(20000,20))
        for j in [1,2,3,4,5,6,9]:
            v=scores[:,0]-scores[:,j]
            close(result[name]['contrast'][METHODS[j]],[v.mean(),*np.percentile(v[draw].mean(1),[2.5,97.5])])
        print('Verified',name,flush=True)
    assert result==combine(rebuilt)
    assert len(records)==120
    independent(records)
    print('Verified all 120 lifetimes, probe ledgers and paired summaries.')
