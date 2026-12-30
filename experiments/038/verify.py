"""Reconstruct all decisions, including paths that never receive a probe outcome."""
import json
import numpy as np
from run import BASE,SEEDS,N,B,CASES,METHODS,P,world,prior,load,readouts,run
from score import aggregate,measure,decide,U

peak=0.
def check(x,y,tol=2e-6):
    global peak
    e=float(np.max(np.abs(np.asarray(x,dtype=float)-y)))
    assert e<tol,e
    peak=max(peak,e)


def archive():
    result=json.loads((BASE/'summary.json').read_text())
    assert len(list((BASE/'runs').glob('*.npz')))==40
    items=[]
    rows={}
    scores={}
    for c in CASES:
        rows[c]=[]
        for j,s in enumerate(SEEDS):
            a=load(s,c)
            for k,v in world(s,c).items():np.testing.assert_array_equal(a[k],v)
            assert np.all((a['pick']>=0)&(a['pick']<4))
            check(a['pick'][:,0]+4,a['ref'])
            check(a['pick'][:B],a['pick'][:B,:1])
            check(a['pred'][:B],a['pred'][:B,:1])
            check(np.sort(a['pick'][B:,1].reshape(-1,4)),np.arange(4))
            check(a['local'][B:2*B,:4],np.einsum('tij,ij->ti',a['x'][B:2*B,:4],a['state'][4,0,:8].reshape(4,2)))
            assert (a['end'][B:2*B]>=8).all()
            if c=='Fault':
                o=items[j]
                for k in ['ref','end','schedule','init','labels','x','noise','independent','fault','cycle','reserve','z']:
                    check(a[k],o[k])
                check(a['state'][:5],o['state'][:5])
                q=int(a['fault'])+4
                target=o['y'].copy()
                x=a['x'][B:3*B,q]
                target[B:3*B,q]=(x@a['b'][q])+(x@a['v'][q])*a['independent'][B:3*B]+a['noise'][B:3*B,q]
                check(target,a['y'])
            v=measure(a)
            p=readouts(a)
            i=np.arange(N)
            check(p[i,:,0,a['end']//8],a['pred'])
            check(p[:,0,1],p[:,0,0])
            y=a['y'].reshape(N,3,4)[i,a['end']//4]
            mask=(a['end'][:,None]%4!=np.arange(4))&(i[:,None]>=B)
            e=a['pred'].transpose(0,2,1)[mask].astype(float)-y[mask,None]
            q=a['local'].reshape(N,2,4)[i,a['end']//8][mask]-y[mask]
            check(1-(e**2).sum(0)/(q@q),v[U]['saved'][:P])
            for k,g in [('A',0),('C',1)]:
                for j,name in [(1,'Common'),(3,'Old')]:
                    target=a['y'][-1024:,8*g:8*g+4]
                    err=p[-1024:,:,j,g]-target[:,None]
                    local=a['local'][-1024:,4*g:4*g+4]-target
                    check(1-(err**2).sum((0,2))/(local**2).sum(),v['Final '+name+' '+k]['saved'][:P])
            rows[c].append(v)
            items.append(a)
        assert rows[c]==result['rows'][c]
        scores[c]=aggregate(rows[c])
        assert scores[c]==result['scores'][c]
        t=np.array([v[U]['saved'] for v in rows[c]])
        idx=np.random.default_rng(838).choice(20,(20000,20))
        for j,m in enumerate(METHODS):
            check(np.quantile((t[:,j]-t[:,0])[idx].mean(1),[.025,.975]),
                  result['decision']['worlds'][c][m]['contrasts']['Random'][1:])
    assert decide(rows,scores)==result['decision']
    print('Schedules, data, masked targets, scores and contrasts passed',flush=True)
    orig=prior.sparse(items)
    for i,a in enumerate(items):
        check(a['pred'][:,0],orig['pred'][i,np.arange(N),a['end']//8,2])
        check(a['local'],orig['pred'][i,:,:,9].reshape(N,8))
    print('Random reproduced 037 Teach in all streams',flush=True)
    return items


def independent(items):
    n=len(items)
    def stack(k):return np.stack([a[k] for a in items])
    rr=np.repeat(np.arange(n),P)
    m=len(rr)
    i=np.arange(m)
    policy=i%P
    x,y,ref,end,cycle,explore,d=map(stack,['x','y','ref','end','cycle','reserve','schedule'])
    snap=stack('state')
    b,pay,bids,states,actual,writes=map(stack,['pick','credit','bids','states','pred','writes'])
    w=stack('init')[rr].reshape(m,12,2,2)
    u=np.zeros((m,12,2))
    alpha=np.zeros((m,4,3))
    weights=np.zeros((m,8,32))
    hist=np.zeros((m,16,2))
    stats=np.zeros((m,64,2))
    diag=json.loads((BASE/'diagnostic.json').read_text())
    def checkpoint(t):
        vec=np.column_stack([a.reshape(m,-1) for a in [u,w,weights,hist,stats,alpha]])
        check(vec,snap[:,t//1024].reshape(m,-1))
    def inner(x,y):return (x*y).sum(-1)
    for t in range(N):
        j=t%4
        if t%1024==0:checkpoint(t)
        if not j:
            features=hist.reshape(m,32)
            packet=(weights@features[...,None]).reshape(m,4,2).clip(-2,2)
            total=stats.sum(1)
            g=(total[:,0]/(.25+total[:,1])).clip(0,1)
            slot=t//4%64
            stats[:,slot]=0.
            news=[]
        a=x[rr,t]
        h=(w@a[...,None])[...,0]
        loc=inner(u,a)
        early=packet[:,j]*g[:,None]
        ins=a[:,4:8]
        phi=np.stack([ins[:,:,0]**2,ins[:,:,1]*ins[:,:,0]*np.sqrt(2.),ins[:,:,1]**2],-1)
        score=inner(alpha,phi)
        score[policy==2]=np.sum(h[policy==2,4:8]**2,2)
        check(score,bids[:,t].reshape(m,4))
        q=ref[rr,t]-4
        if t>=B:
            q=np.where(policy==1,cycle[rr,t],q)
            use=(policy>=2)&((policy==5)|(~explore[rr,t]))
            q=np.where(use,score.argmax(1),q)
        np.testing.assert_array_equal(q,b[:,t].ravel())
        def revised(r):
            hh=h[i,r]
            v=y[rr,t,r]-loc[i,r]
            mat=.25*np.eye(2)+hh[:,:,None]*hh[:,None,:]
            rhs=.25*early+v[:,None]*hh
            return np.linalg.solve(mat,rhs[...,None])[...,0].clip(-2,2)
        s=revised(q+4)
        common=revised(ref[rr,t])
        check(np.stack([s,common,early],1),states[:,t].reshape(m,3,2))
        if t==2*B:
            probe=np.stack([loc[:,:4]+inner(h[:,:4],revised(np.full(m,k+4))[:,None]) for k in range(4)],1)
            check(probe,np.array([r['pred'] for c in CASES for r in diag[c]['rows']]).reshape(m,4,4))
        aidx=end[rr,t]
        target=aidx[:,None]//8*8+np.arange(4)
        result=loc[i[:,None],target]+inner(h[i[:,None],target],s[:,None])
        check(result,actual[:,t].reshape(m,4))
        bb=q+4
        residual=y[rr,t,bb]-loc[i,bb]
        future=inner(h[i,bb],packet[:,j])
        stats[:,slot,0]+=residual*future
        stats[:,slot,1]+=future**2
        surprise=(residual-g*future)**2
        base=y[rr,t,aidx]-loc[i,aidx]
        benefit=(base-inner(h[i,aidx],early))**2-(base-inner(h[i,aidx],s))**2
        check(np.column_stack([surprise,benefit]),pay[:,t].reshape(m,2))
        delta=np.where(policy==3,surprise,benefit)-score[i,q]
        alpha[i,q]=(alpha[i,q]+.08*(delta*(policy>=3))[:,None]*phi[i,q]).clip(-2,2)
        news.append(s)
        if j==3:
            z=np.stack(news,1)
            update=(z-packet).reshape(m,8)
            weights=(weights+.16*update[:,:,None]*features[:,None,:]/(1+inner(features,features))[:,None,None]).clip(-2,2)
            hist=np.concatenate([z[:,::-1],hist[:,:12]],1)
        source_b=np.isin(d[rr,t],[1,2])
        src=np.where(source_b,bb,aidx)
        dst=np.where(source_b,aidx,bb)
        hh=h[i,src]
        state=(hh*((y[rr,t,src]-loc[i,src])/(.25+inner(hh,hh)))[:,None]).clip(-2,2)
        ft=state[:,:,None]*a[i,dst,None,:]
        e=y[rr,t,dst]-loc[i,dst]-inner(h[i,dst],state)
        w[i,dst]=(w[i,dst]+ft*(.16*e/(1+(ft**2).sum((1,2))))[:,None,None]).clip(-2,2)
        check(w[i,aidx]*source_b[:,None,None],writes[:,t].reshape(m,2,2))
        for k in [aidx,bb]:
            u[i,k]=(u[i,k]+.01*a[i,k]*(y[rr,t,k]-loc[i,k])[:,None]).clip(-2,2)
    checkpoint(N)
    print('Independent bids, choices, predictions, returns, learning and checkpoints verified',peak,flush=True)


def mask():
    records=[]
    original=load(SEEDS.start,'Fault')
    for j in range(P):
        a=world(SEEDS.start,'Fault')
        other=np.arange(12)[None]
        missing=(other!=a['end'][:,None])&(other!=4+original['pick'][:,j,None])
        a['y'][missing]+=9
        records.append(a)
    a=world(SEEDS.start,'Fault')
    t=2*B
    a['x'][B:t,:4]=1.5
    a['y'][t,a['end'][t]]+=7
    a['y'][t+1:]=-3
    records.append(a)
    answer=run(records)
    for j,z in enumerate(answer[:-1]):
        for k in ['pick','bids','pred','state','credit','writes']:
            np.testing.assert_array_equal(z[k][:,j],original[k][:,j])
        np.testing.assert_array_equal(z['states'][:,j,[0,2]],original['states'][:,j,[0,2]])
    for k in ['bids','pred','states','pick']:
        np.testing.assert_array_equal(answer[-1][k][:t+1],original[k][:t+1])
    print('Masks, timing and evaluator isolation passed')


if __name__=='__main__':
    independent(archive())
    mask()
