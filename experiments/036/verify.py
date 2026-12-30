"""Audit a saved campaign with 035 regression and an independent sequential reconstruction."""
import numpy as np
import json
from run import BASE,world,SEEDS,CASES,N,B,WINDOW,load,previous,run
from score import measure,aggregate,decide

peak=0.
def check(x,y):
    global peak
    e=float(np.max(np.abs(np.asarray(x,dtype=float)-y)))
    assert e<7e-7,e
    peak=max(peak,e)


def audit():
    assert len(list((BASE/'runs').glob('*.npz')))==40
    result=json.loads((BASE/'summary.json').read_text())
    allrows=[]
    records=[]
    for c in CASES:
        rows=[]
        for seed in SEEDS:
            a=load(seed,c)
            for k,v in world(seed,c).items():np.testing.assert_array_equal(v,a[k])
            if c=='Scrambled':
                o=records[seed-SEEDS.start]
                for k in ['x','labels','noise','schedule','v','b','pick','init']:check(a[k],o[k])
                check(a['z'],o['z'][a['order']])
            check(a['pick'],np.random.default_rng([seed,36]).integers(4,size=N))
            d=a['schedule']
            check(np.sort(d[B:2*B].reshape(-1,32)),2+np.arange(32)//16)
            check(np.sort(np.r_[d[:B],d[2*B:]].reshape(-1,32)),np.arange(32)//8)
            p=a['pred'].astype(float)
            check(p[B:2*B+1,0,0],p[B:2*B+1,0,8])
            row=measure(a)
            for key,t,g in [('Absent A',np.arange(N)[WINDOW],0),('Lifetime Active',np.arange(N),(d>=2).astype(int))]:
                y=a['y'].reshape(N,3,4)[t,2*g]
                err=p[t,g]-y[:,None]
                loss=(err**2).sum((0,2))
                check(1-loss/loss[10],row[key]['saved'][:11])
                x=np.vstack([(err[:,j]-err[:,10]).ravel() for j in [1,2]])
                actual=err[:,10].ravel()
                forecast=actual-x.T@np.linalg.pinv(x@x.T)@(x@actual)
                check(1-forecast@forecast/loss[10],row[key]['saved'][-1])
            q=a['pick'][WINDOW]+4
            same=a['labels'][q,None]==a['labels']
            z=a['z'][WINDOW].copy()
            z[np.arange(len(q)),a['labels'][q]]*=-1
            x=a['x'][WINDOW]
            target=(x*a['b']).sum(-1)+z[:,a['labels']]*(x*a['v']).sum(-1)+a['noise'][WINDOW]
            check(target,a['twin'])
            clear=np.abs((target-a['y'][WINDOW])[np.arange(len(q)),q])>=1.2
            check(clear.sum(),row.get('clear',clear.sum()))
            if c=='Ordered':
                for k,use in [('affected',same[:,:4]),('hidden',~same[:,:4])]:
                    select=clear[:,None]&use
                    total=0.
                    for pred,y in [(p[WINDOW,0],a['y'][WINDOW,:4]),(a['tp'].astype(float),target[:,:4])]:
                        total+=((pred.transpose(0,2,1)[select]-y[select,None])**2).sum(0)
                    check(1-total/total[10],row['Clear '+k]['saved'][:11])
            rows.append(row)
            records.append(a)
        assert rows==result['rows'][c] and aggregate(rows)==result['scores'][c]
        allrows.append(rows)
    assert decide(*allrows)==result['decision']
    d=np.array([r['Absent A']['saved'][0]-r['Absent A']['saved'][-1] for r in allrows[0]])
    ix=np.random.default_rng(836).choice(20,(20000,20))
    check(np.quantile(d[ix].mean(1),[.025,.975]),result['decision']['contrasts']['Absent A vs Best'][1:])
    print('Records and scores checked',flush=True)
    return records


def regression(records):
    old=previous.run(records)
    for i,a in enumerate(records):
        check(old['pred'][i,:,:, [0,7,8]],a['pred'].transpose(2,0,1,3)[[9,10,7]])
        check(old['packets'][i,:,0],a['p'])
        check(old['measured'][i],a['measured'])
        check(old['state'][i,:,:328],a['state'][:,:328])
        check(old['state'][i,:,-40:-8],a['state'][:,328:])
    print('035 regression passed',flush=True)


def replay(records):
    def stack(k):return np.stack([a[k] for a in records])
    def inner(a,b):return (a*b).sum(-1)
    n=len(records)
    i=np.arange(n)
    x=stack('x').reshape(n,N,3,4,2)
    y=stack('y').reshape(n,N,3,4)
    twin=stack('twin')
    pick=stack('pick')
    schedule=stack('schedule')
    pred=stack('pred')
    tp=stack('tp')
    calibrated=stack('weights')
    future=stack('p')
    w=stack('init')
    u=np.zeros_like(w[...,0,:])
    ring=np.zeros((n,64,4))
    def solve(h,e,prior):
        ht=h.swapaxes(-1,-2)
        rhs=(ht@e[...,None])+.25*prior[...,None]
        return np.linalg.solve(ht@h+.25*np.eye(2),rhs)[...,0].clip(-2,2)
    for t in range(N):
        if t%4==0:
            sums=ring.sum(1)
            g,alpha=(sums[:,::2]/(.25+sums[:,1::2])).clip(0,1).T
            ring[:,(t//4)%64]=0.
        if t==B:frozen=u.copy(),w.copy()
        check(np.column_stack([g,alpha]),calibrated[:,t])
        j=pick[:,t]
        h=(w@x[:,t,...,None])[...,0]
        local=inner(u,x[:,t])
        err=y[:,t]-local
        p=future[:,t]
        f=g[:,None]*p
        e=h[i,1,j]
        if t>=B:
            old_u=inner(frozen[0],x[:,t])
            old_h=(frozen[1]@x[:,t,...,None])[...,0]
        else:old_u,old_h=local,h
        def answer(r):
            def one(prior):
                return (prior+e*((r[i,j]-inner(e,prior))/(.25+inner(e,e)))[:,None]).clip(-2,2)
            c=one(np.zeros_like(p))
            center=one(f)
            live=solve(h[:,1],r,np.zeros_like(f))
            states=np.stack([center,c,f,one(p),alpha[:,None]*f+(1-alpha[:,None])*c,
                     (c+f).clip(-2,2),solve(h[:,1],r,f),live,center,p,np.zeros_like(p)],1)
            out=local[:,::2,None,:]+states[:,None]@h[:,::2].swapaxes(-1,-2)
            out[:,:,8]=old_u[:,::2]+inner(old_h[:,::2],center[:,None,None])
            return out,live,c
        if WINDOW.start<=t<WINDOW.stop:
            k=t-WINDOW.start
            check(answer(twin[:,k,4:8]-local[:,1])[0][:,0],tp[:,k])
        forecast,live,c=answer(err[:,1])
        check(forecast,pred[:,t])
        ring[:,(t//4)%64]+=np.column_stack([inner(p,live),inner(p,p),inner(f-c,live-c),inner(f-c,f-c)])
        a=schedule[:,t]
        endpoint=2*(a>=2).astype(int)
        b_source=(a==1)|(a==2)
        src=np.where(b_source,1,endpoint)
        dest=np.where(b_source,endpoint,1)
        state=solve(h[i,src],err[i,src],np.zeros_like(f))
        feat=state[:,None,:,None]*x[i,t,dest,:,None,:]
        factor=.16*(err[i,dest]-inner(h[i,dest],state[:,None]))/(1+(feat**2).sum((2,3)))
        w[i,dest]=(w[i,dest]+feat*factor[...,None,None]).clip(-2,2)
        for group in [1,endpoint]:
            u[i,group]=(u[i,group]+.01*err[i,group,:,None]*x[i,t,group]).clip(-2,2)
    print('All controls, one-shot interventions and early-only access passed. Max deviation',peak,flush=True)


def perturb():
    a=[world(SEEDS.start,c) for c in CASES]
    t=2*B
    j=np.random.default_rng([SEEDS.start,36]).integers(4,size=N)[t]+4
    for r in a:
        r['x'][B:t,:4]=3
        r['y'][B:t,:4]=-9
        r['y'][t,np.arange(12)!=j]+=8
        r['x'][t+1:]=.5
    for c,v in zip(CASES,run(a)):
        actual=load(SEEDS.start,c)
        check(v['state'][:9],actual['state'][:9])
        check(v['p'][:t+4],actual['p'][:t+4])
        check(v['weights'][:t+4],actual['weights'][:t+4])
        idx=[0,1,2,3,4,5,8,9,10]
        check(v['pred'][t,:,idx],actual['pred'][t,:,idx])
        assert not np.allclose(v['pred'][t,:,6],actual['pred'][t,:,6])
    print('Information masks passed')

if __name__=='__main__':
    records=audit()
    regression(records)
    replay(records)
    perturb()
