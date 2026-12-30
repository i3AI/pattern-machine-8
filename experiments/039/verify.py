"""Independent raw dynamics, measurement timing, learner trajectories and scores."""
import json
import numpy as np
from run import SEEDS,CASES,ORDERS,BASE,N,WARM,B,END,input_rows,load,records,process
from score import measure,aggregate,decide,U

peak=0.
def check(x,y,tol=1e-6):
    global peak
    e=float(np.max(np.abs(np.asarray(x,dtype=float)-y)))
    assert e<tol,e
    peak=max(peak,e)


def generator(a):
    k=CASES.index(str(a['case']))
    rng=np.random.default_rng([int(a['seed']),39,k])
    if k==0:
        # Difference equation on stored displacements, independent of velocity state.
        x=a['position']
        u=x[1:-1]
        strength=np.where((np.arange(2,N)>=B)&(np.arange(2,N)<3*B),.08,.19)
        spring=np.roll(u,1,1)+np.roll(u,-1,1)-2*u
        force=x[2:]-u-.975*(u-x[:-2])+.03*u-strength[:,None]*spring
        check(force,rng.normal(0,.027,(N+WARM,12))[WARM+2:])
        check(a['raw']-x,rng.normal(0,.02,(N,12)))
    else:
        site=rng.integers(48)
        assert site==a['site']
        x=np.unpackbits(a['cells'],axis=1)
        assert (x.sum(1)==19).all()
        check((x.reshape(N,12,4).sum(2).astype(float)-2)/2,a['raw'])
        rng.permutation(48)
        rand=rng.random((N+WARM,48))[WARM+1:]
        road=(site+24*((np.arange(1,N)>=B)&(np.arange(1,N)<3*B)))%48
        lim=np.where(road[:,None]==np.arange(48),.22,.9)
        move=(x[:-1]==1)&(np.roll(x[:-1],-1,1)==0)&(rand<lim)
        check(x[:-1].astype(int)-move+np.roll(move,1,1),x[1:])


def archive():
    result=json.loads((BASE/'summary.json').read_text())
    diag=json.loads((BASE/'diagnostic.json').read_text())
    assert len(list((BASE/'runs').glob('*.npz')))==40
    items=[]
    regenerated=records()
    for c in CASES:
        rows={k:[] for k in ORDERS}
        parts={k:[] for k in ORDERS}
        for s in SEEDS:
            a=load(s,c)
            for k,v in regenerated[len(items)].items():np.testing.assert_array_equal(a[k],v)
            items.append(a)
            generator(a)
            assert (np.sort(a['order'].reshape(4,B),axis=1).ravel()==np.arange(N)).all()
            assert np.array_equal(np.sort(a['perm']),np.arange(12))
            assert (a['end']//4==2*(a['schedule']>=2)).all()
            assert (a['end'][B:2*B]>=8).all()
            assert (a['ref']//4==1).all()
            for k,y in enumerate(input_rows([a])):
                p=a['pred'][k].astype(float)
                r=measure(a,k,y)
                rows[ORDERS[k]].append(r)
                check(p[:B+1,:,:,0][:,:,0],p[:B+1,:,:,0][:,:,2])
                check(p[B:2*B+1,0,0],p[B:2*B+1,0,2])
                t=np.arange(N)
                cols=(a['end']//8)[:,None]*8+np.arange(4)
                mask=cols!=a['end'][:,None]
                yy=y[t[:,None],cols]
                e=p[t,a['end']//8].transpose(0,2,1)-yy[:,:,None]
                loss=(e[mask]**2).sum(0)
                check(1-loss/loss[3],r[U]['saved'])
                v=((e*e)*mask[:,:,None]).sum(1)
                check((v>v[:,3,None]).mean(0),r[U]['harm'])
                bins=[]
                for j in range(16):
                    sl=slice(1024*j,1024*(j+1))
                    ids=cols[sl][mask[sl]]
                    z=e[sl][mask[sl]]
                    cost=sum((group.mean(0)**2)*len(group) for label in np.unique(ids)
                             for group in [z[ids==label]])
                    bins.append((cost[3]-cost)/loss[3])
                parts[ORDERS[k]].append(bins)
        scores={k:aggregate(d) for k,d in rows.items()}
        assert result[c]['rows']==rows and result[c]['scores']==scores
        assert decide(rows,scores)==result[c]['decision']
        for order in ORDERS:
            check(np.mean(parts[order],0),np.array(diag[c][order]['bins'])[:,:,1])
        v=np.asarray([r[U]['saved'] for r in rows['Ordered']])
        ix=np.random.default_rng(839).choice(20,(20000,20))
        check(np.quantile((v[:,0]-v[:,6])[ix].mean(1),[.025,.975]),result[c]['decision']['gaps']['Prior vs Direct'][1:])
    print('Dynamics, assignments, all summaries and independent primary losses passed',flush=True)
    return items


def replay(items):
    def paired(k):return np.repeat(np.stack([a[k] for a in items]),2,0)
    y=input_rows(items)
    n=len(y)
    i=np.arange(n)
    ref,end,role=map(paired,['ref','end','schedule'])
    pred,code,snap=[np.concatenate([a[k] for a in items]) for k in ['pred','code','state']]
    w=paired('init').reshape(n,12,2,2)
    u=np.zeros((n,12,2))
    theta=np.zeros((n,4,2,32))
    memory=np.zeros((n,16,2))
    prev=np.zeros((n,4,2))
    stats=np.zeros((n,64,2))
    last=np.zeros((n,12))
    total=last.copy()
    count=last.copy()
    hist=np.zeros((n,16,4))
    wide=hist.copy()
    direct=[np.zeros((n,8,d)) for d in [32,64,64]]
    def inner(a,b):return (a*b).sum(-1)
    def checkpoint(t):
        a=np.column_stack([v.reshape(n,-1) for v in [u,w,theta,memory,stats,prev,last,total,count,hist,wide,*direct]])
        check(a,snap[:,t//1024])
    for t in range(N):
        if t%1024==0:checkpoint(t)
        j=t%4
        if not j:
            f=memory.reshape(n,32)
            forecast=(theta.reshape(n,8,32)@f[...,None]).reshape(n,4,2).clip(-2,2)
            slot=t//4%64
            sums=stats.sum(1)
            gain=(sums[:,0]/(.25+sums[:,1])).clip(0,1)
            stats[:,slot]=0.
            messages=[]
        if t==B:frozen=u.copy(),w.copy()
        x=np.stack([np.ones_like(last),last],-1)
        local=u[:,:,0]+u[:,:,1]*last
        h=w[:,:,:,0]+w[:,:,:,1]*last[:,:,None]
        early=forecast[:,j]*gain[:,None]
        prior=local+inner(h,early[:,None])
        late=local+inner(h,prev[:,j,None])
        prev[:,j]=early
        old=prior
        if t>=B:
            old=inner(frozen[0],x)+inner((frozen[1]@x[...,None])[...,0],early[:,None])
        raw=np.stack([prior,late,old,local,last,total/np.maximum(count,1)],1)[:,:,END]
        expected=pred[:,t].transpose(0,2,1,3).reshape(n,11,8)
        check(raw,expected[:,:6])
        a,b=end[:,t],ref[:,t]
        col=a%4+4*(a//8)
        for m,features in enumerate([hist[:,:8],hist,wide]):
            k=features.reshape(n,-1)
            result=local[:,END]+(direct[m]@k[...,None])[...,0]
            check(result,expected[:,m+6])
            err=y[i,t,a]-result[i,col]
            direct[m][i,col]=(direct[m][i,col]+.16*k*(err/(1+inner(k,k)))[:,None]).clip(-2,2)
        hb=h[i,b]
        r=y[i,t,b]-local[i,b]
        lhs=.25*np.eye(2)+hb[...,None]*hb[:,None]
        rhs=r[:,None]*hb
        states=np.linalg.solve(lhs,np.stack([rhs,rhs+.25*early],-1)).transpose(0,2,1).clip(-2,2)
        check(np.concatenate([early[:,None],states],1),code[:,t])
        check(local[:,None,END]+states@h[:,END].transpose(0,2,1),expected[:,9:])
        messages.append(states[:,1])
        measured=inner(hb,forecast[:,j])
        stats[:,slot,0]+=measured*r
        stats[:,slot,1]+=measured**2
        if j==3:
            z=np.stack(messages,1)
            theta=(theta+.16*(z-forecast)[...,None]*f[:,None,None]/(1+inner(f,f))[:,None,None,None]).clip(-2,2)
            memory=np.concatenate([z[:,::-1],memory[:,:12]],1)
        from_b=np.isin(role[:,t],[1,2])
        src=np.where(from_b,b,a)
        dst=np.where(from_b,a,b)
        v=h[i,src]
        m=(v*((y[i,t,src]-local[i,src])/(.25+inner(v,v)))[:,None]).clip(-2,2)
        phi=m[...,None]*x[i,dst,None]
        error=y[i,t,dst]-local[i,dst]-inner(h[i,dst],m)
        w[i,dst]=(w[i,dst]+phi*(.16*error/(1+(phi**2).sum((1,2))))[:,None,None]).clip(-2,2)
        for ix in [a,b]:
            u[i,ix]=(u[i,ix]+.02*x[i,ix]*((y[i,t,ix]-local[i,ix])/(1+inner(x[i,ix],x[i,ix])))[:,None]).clip(-2,2)
            last[i,ix]=y[i,t,ix]
            total[i,ix]+=last[i,ix]
            count[i,ix]+=1
        hist=np.roll(hist,1,axis=1)
        hist[:,0]=(np.arange(4)==b[:,None]-4)*y[i,t,b,None]
        wide=np.roll(wide,1,axis=1)
        wide[:,0]=y[:,t,4:8]
    checkpoint(N)
    print('Independent replay passed, maximum absolute difference',peak,flush=True)


def perturb(items):
    data=[items[0],items[20]]
    y=input_rows(data)
    for a,z in zip(data,y.reshape(2,2,N,12)):
        mask=(np.arange(12)!=a['ref'][:,None])&(np.arange(12)!=a['end'][:,None])
        z[:,mask]+=5
    v=process(data,y)
    for key in ['pred','code','state']:
        actual=np.concatenate([a[key] for a in data])
        if key=='pred':
            assert not np.array_equal(actual[:,:,:,8],v[key][:,:,:,8])
            actual=np.delete(actual,8,axis=3)
            obs=np.delete(v[key],8,axis=3)
        elif key=='state':
            obs=np.delete(v[key][:,:,:-512],np.s_[-832:-768],axis=2)
            actual=np.delete(actual[:,:,:-512],np.s_[-832:-768],axis=2)
        else:obs=v[key]
        np.testing.assert_array_equal(actual,obs)
    z=input_rows(data)
    t=2*B
    z[:,t:]+=3
    q=process(data,z)
    expected=np.concatenate([a['pred'] for a in data])
    np.testing.assert_array_equal(expected[:,t,:,:9],q['pred'][:,t,:,:9])
    assert not np.array_equal(expected[:,t,:,10],q['pred'][:,t,:,10])
    np.testing.assert_array_equal(q['code'][:,t:t+4,0],v['code'][:,t:t+4,0])
    print('Hidden outcomes, first blind forecast and future packet isolation passed')

if __name__=='__main__':
    data=archive()
    replay(data)
    perturb(data)
