"""Independent reconstruction. Rows in a batch are separate worlds."""
import json
import numpy as np
from run import BASE,SEEDS,CASES,N,B,world,dense,sparse,load
from score import aggregate,measure,decide,H,U,WINDOWS

peak=0.
def check(x,y):
    global peak
    e=float(np.max(np.abs(np.asarray(x,dtype=float)-y)))
    assert e<1e-6,e
    peak=max(peak,e)


def records():
    result=json.loads((BASE/'summary.json').read_text())
    extra=json.loads((BASE/'diagnostic.json').read_text())
    assert len(list((BASE/'runs').glob('*.npz')))==40
    items=[]
    allrows=[]
    for c in CASES:
        rows=[]
        for j,s in enumerate(SEEDS):
            a=load(s,c)
            a["seed"]=int(a["seed"])
            for k,v in world(s,c).items():np.testing.assert_array_equal(a[k],v)
            if c=='Scrambled':
                for k in ['x','b','v','noise','schedule','labels','init','ref','end']:check(a[k],items[j][k])
                check(a['z'],items[j]['z'][a['order']])
            items.append(a)
            assert np.all(a['end']//4==2*(a['schedule']>=2))
            assert np.all(a['ref']//4==1)
            assert np.min(a['end'][B:2*B])>=8
            check(a['pred'][B:2*B+1,0,0],a['pred'][B:2*B+1,0,7])
            v=measure(a)
            rows.append(v)
            def test(t,g,mask,k,expected):
                target=a['y'].reshape(N,3,4)[t,2*g]
                z=a['pred'][t,g].astype(float)
                diff=z.transpose(0,2,1)[mask]-target[mask,None]
                loss=(diff**2).sum(0)
                check(1-loss/loss[9],expected[k]['saved'])
                if 'mse' in expected[k]:check((diff**2).mean(0),expected[k]['mse'])
            t=np.arange(N)
            g=a['end']//8
            test(t,g,a['end'][:,None]!=8*g[:,None]+np.arange(4),U,v)
            t=np.arange(*WINDOWS['Absent'])
            mask=a['labels'][None,:4]!=a['labels'][a['ref'][t,None]]
            test(t,0,mask,H,v)
            if c=='Ordered':
                hidden=(mask*a['labels'][:4]).sum(1)//2
                parent=t-np.take([7,13],hidden)
                grand=2*parent-t
                for idx in range(4):
                    selected=((a['labels'][a['ref'][parent]]==hidden)==bool(idx&2))&(
                              (a['labels'][a['ref'][grand]]==hidden)==bool(idx&1))
                    assert selected.sum()==extra['rows'][j][idx]['count']
                    test(t[selected],0,mask[selected],idx,extra['rows'][j])
        allrows.append(rows)
        assert rows==result['rows'][c] and aggregate(rows)==result['scores'][c]
    assert decide(*allrows)==result['decision']
    for k in [U,H]:
        scores=np.array([v[k]['saved'] for v in allrows[0]])
        ix=np.random.default_rng(837).choice(20,(20000,20))
        for j,name in [(1,'Recall'),(2,'Teach')]:
            d=(scores[:,j]-scores[:,0])[ix].mean(1)
            check(np.quantile(d,[.025,.975]),result['decision']['contrasts'][k+' '+name+' vs Project'][1:])
    for a,v in zip(items,dense.run(items)):
        check(a['dense_state'],v['state'])
        check(a['pred'][:,:,10],v['pred'][:,:,0])
    print('Exposures, paired streams, scores, diagnostics and 036 regression passed',flush=True)
    return items


def replay(items):
    n=len(items)
    i=np.arange(n)
    def stack(k):return np.stack([a[k] for a in items])
    x,y,b,e,d=map(stack,['x','y','ref','end','schedule'])
    w=stack('init').reshape(n,12,2,2)
    u=np.zeros((n,12,2))
    theta=np.zeros((n,5,4,2,32))
    memory=np.zeros((n,5,16,2))
    prev=np.zeros((n,4,2))
    stats=np.zeros((n,5,64,2))
    raw,gain,pred,obs,snap=map(stack,['raw','gain','pred','obs','state'])
    def inner(x,y):return (x*y).sum(-1)
    def check_state(k):
        actual=np.column_stack([a.reshape(n,-1) for a in (u,w,theta,memory,prev,stats)])
        check(actual,snap[:,k//1024])
    def project(h,r,prior):
        return (h[:,None]*(r[:,None]-inner(prior,h[:,None]))[...,None]/(.25+inner(h,h))[:,None,None])
    for t in range(0,N,4):
        if t%1024==0:check_state(t)
        if t==B:fixed=u.copy(),w.copy()
        f=memory.reshape(n,5,32)
        packet=(theta.reshape(n,5,8,32)@f[...,None]).reshape(n,5,4,2).clip(-2,2)
        check(packet.swapaxes(1,2),raw[:,t:t+4])
        slot=(t//4)%64
        acc=stats.sum(2)
        g=(acc[...,0]/(.25+acc[...,1])).clip(0,1)
        check(g,gain[:,t//4])
        stats[:,:,slot]=0
        data=[]
        for j in range(4):
            k=t+j
            local=inner(u,x[:,k])
            hs=(w@x[:,k,...,None])[...,0]
            rb=y[i,k,b[:,k]]-local[i,b[:,k]]
            hb=hs[i,b[:,k]]
            check(np.column_stack([hb,rb]),obs[:,k])
            p=packet[:,:,j]
            forecast=p*g[...,None]
            # Independent 2x2 ridge solve centered on each prior.
            priors=np.concatenate([forecast,np.zeros((n,1,2)),forecast[:,:1],prev[:,j,None]],1)
            mat=hb[...,None]*hb[:,None]+.25*np.eye(2)
            rhs=(hb*rb[:,None])[:,None]+.25*priors
            s=np.linalg.solve(mat,rhs.transpose(0,2,1)).transpose(0,2,1).clip(-2,2)
            current=s[:,5].copy()
            s[:,6]=forecast[:,0]
            states=np.concatenate([s[:,:7],s[:,:1],s[:,7:],np.zeros((n,1,2))],1)
            prev[:,j]=forecast[:,0]
            for number,start in enumerate([0,8]):
                sel=slice(start,start+4)
                actual=local[:,None,sel]+states@hs[:,sel].transpose(0,2,1)
                if k>=B:
                    a=x[:,k,sel]
                    h=(fixed[1][:,sel]@a[...,None])[...,0]
                    actual[:,7]=inner(fixed[0][:,sel],a)+inner(h,s[:,:1])
                check(actual,pred[:,k,number,:10])
            data.append(s[:,[5,1,2,5,5]])
            z=inner(p,hb[:,None])
            stats[:,:,slot,0]+=z*rb[:,None]
            stats[:,:,slot,1]+=z*z
            he=hs[i,e[:,k]]
            re=y[i,k,e[:,k]]-local[i,e[:,k]]
            teach=project(hb,rb,p)
            teach[:,2]=s[:,2]-p[:,2]
            teach[:,3]=current-p[:,3]
            teach[:,4]=project(he,re,p[:,4:5])[:,0]
            theta[:,:,j]=(theta[:,:,j]+.16*teach[...,None]*f[:,:,None]/(1+inner(f,f))[:,:,None,None]).clip(-2,2)
            sender=np.isin(d[:,k],[1,2])
            source=np.where(sender,b[:,k],e[:,k])
            dest=np.where(sender,e[:,k],b[:,k])
            h=hs[i,source]
            code=(h*((y[i,k,source]-local[i,source])/(.25+inner(h,h)))[:,None]).clip(-2,2)
            phi=code[:,:,None]*x[i,k,dest,None,:]
            error=y[i,k,dest]-local[i,dest]-inner(hs[i,dest],code)
            w[i,dest]=(w[i,dest]+.16*phi*(error/(1+(phi**2).sum((1,2))))[:,None,None]).clip(-2,2)
            for col in [b[:,k],e[:,k]]:
                u[i,col]=(u[i,col]+.01*x[i,k,col]*(y[i,k,col]-local[i,col])[:,None]).clip(-2,2)
        memory=np.concatenate([np.stack(data[::-1],2),memory[:,:,:12]],2)
    check_state(N)
    print('Independent sequential replay passed. Maximum deviation',peak,flush=True)


def perturb():
    t=2*B
    worlds=[world(SEEDS.start,c) for c in CASES]
    for a in worlds:
        missing=(np.arange(12)!=a['ref'][:,None])&(np.arange(12)!=a['end'][:,None])
        a['y'][missing]+=25
    z=sparse(worlds)
    for i,c in enumerate(CASES):
        a=load(SEEDS.start,c)
        for k in z:np.testing.assert_array_equal(z[k][i],a[k][:,:,:10] if k=='pred' else a[k])
    for a in worlds:
        a['x'][B:t,:4]=-3
        a['y'][t,a['end'][t]]+=30
        a['x'][t+1:]=0
        a['y'][t+1:]=-10
    v=sparse(worlds)
    for k,end in [('pred',t+1),('raw',t+4),('gain',t//4+1),('state',9)]:
        start=t if k=='pred' else 0
        np.testing.assert_array_equal(v[k][:,start:end],z[k][:,start:end])
    print('Missing outcome, return and packet timing tests passed')


if __name__=='__main__':
    replay(records())
    perturb()
