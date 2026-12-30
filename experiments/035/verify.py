"""Reconstruct the predictions independently from the active inputs and check the records."""
import json
import numpy as np
from run import BASE,SEEDS,CASES,N,B,world,load,run
from score import aggregate,measure

peak=0.
def close(x,y):
    global peak
    err=np.max(np.abs(x-y))
    peak=max(peak,float(err))
    assert err<7e-7,err

def mask():
    a=[world(83500,k) for k in CASES]
    # Every A input and outcome during disconnection is arbitrary. Scrub the
    # return block outcomes and the entire subsequent stream too.
    for z in a:
        z['x'][B:2*B,:4]=.5
        z['y'][B:2*B,:4]=17
        z['y'][2*B:]=0
        z['x'][2*B+4:]=0
    result=run(a)
    for i,k in enumerate(CASES):
        v=load(83500,k)
        for key in ('packets','measured'):
            end=2*B+4 if key=='packets' else 2*B
            np.testing.assert_array_equal(result[key][i,:end],v[key][:end])
        np.testing.assert_array_equal(result['state'][i,:9],v['state'][:9])
        np.testing.assert_array_equal(result['pred'][i,2*B,:,:8],v['pred'][2*B,:,:8])
        np.testing.assert_array_equal(result['pred'][i,2*B:2*B+4,:,6],v['pred'][2*B:2*B+4,:,6])
    print('Inactive A and return-block perturbations passed',flush=True)


def check_records():
    result=json.loads((BASE/'summary.json').read_text())
    records=[]
    rows={k:[] for k in CASES}
    assert len(list((BASE/'runs').glob('*.npz')))==40
    for s in SEEDS:
        ordered,shuffled=[load(s,c) for c in CASES]
        for k in ['x','noise','b','v','labels','init','schedule']:
            np.testing.assert_array_equal(ordered[k],shuffled[k])
        assert np.array_equal(shuffled['z'],ordered['z'][shuffled['order']])
        for j in range(0,N,B):
            assert np.array_equal(np.sort(shuffled['order'][j:j+B]),np.arange(j,j+B))
        for case,a in zip(CASES,[ordered,shuffled]):
            for k,x in world(s,case).items():np.testing.assert_array_equal(a[k],x)
            d=a['schedule']
            assert (d[B:2*B]>=2).all()
            assert (np.sort(d[B:2*B].reshape(-1,32))==2+np.arange(32)//16).all()
            assert (np.sort(np.r_[d[:B],d[2*B:]].reshape(-1,32))==np.arange(32)//8).all()
            assert np.allclose(np.linalg.norm(a['x'],axis=2),1)
            p=a['pred'].astype(float)
            assert np.array_equal(p[B:2*B+1,0,0],p[B:2*B+1,0,6])
            assert np.array_equal(p[:B,:,0],p[:B,:,2])
            row=measure(a)
            for key,g,t in [('Absent',0,np.arange(2*B-1024,2*B)),('Lifetime',(d>=2).astype(int),np.arange(N)),
                            ('First tick',0,np.array([2*B])),('First block',0,np.arange(2*B,2*B+4))]:
                err=p[t,g]-a['y'].reshape(N,3,4)[t,2*g,None,:]
                loss=(err**2).sum((0,2))
                path=2 if key=='Lifetime' else 0
                close(1-loss/loss[7],row[key]['saved'][path])
                close((np.linalg.norm(err,axis=2)>np.linalg.norm(err[:,7],axis=1)[:,None]).mean(0),row[key]['harm'][path])
            rows[case].append(row)
            records.append(a)
    for c in CASES:
        assert aggregate(rows[c],c)==result[c]
        saved=np.array([a['Absent']['saved'][0] for a in rows[c]])
        delta=saved[:,0]-saved[:,1]
        ix=np.random.default_rng(835).choice(20,(20000,20))
        close(np.quantile(delta[ix].mean(1),[.025,.975]),result[c]['contrasts']['Absent A vs Joint'][1:])
    print('Generators, all summaries and primary outcomes verified',flush=True)
    return records


def replay(records):
    def stack(name):return np.stack([a[name] for a in records])
    n=len(records)
    x=stack('x').reshape(n,N,3,4,2)
    y=stack('y').reshape(n,N,3,4)
    schedule=stack('schedule')
    saved=stack('state')
    p=stack('pred')
    packets=stack('packets')
    codes=stack('measured')
    w=stack('init')
    u=np.zeros_like(w[...,0,:])
    shared=np.zeros((n,8,32))
    joint=shared.copy()
    direct=np.zeros((n,4,2,4,2,32))
    hist=np.zeros((n,16,2))
    prev=np.zeros((n,4,2))
    i=np.arange(n)
    def inner(a,b):return (a*b).sum(-1)
    def snap(k):
        actual=np.column_stack([a.reshape(n,-1) for a in (u,w,shared,joint,direct,hist,prev)])
        close(actual,saved[:,k//1024])
    for k in range(0,N,4):
        if k%1024==0:snap(k)
        if k==B:fixed=shared.copy(),w.copy(),u.copy()
        features=hist.reshape(n,32)
        def packet(weights):
            return (weights@features[...,None]).reshape(n,-1,2).clip(-2,2)
        main=packet(shared)
        alt=packet(joint)
        before=packet(fixed[0]) if k>=B else main
        direct_packet=packet(direct.reshape(n,-1,32)).reshape(n,4,2,4,2)
        issued=np.stack([main,alt,before,np.repeat(hist[:,:1],4,axis=1),prev],axis=2)
        close(issued,packets[:,k:k+4])
        new=[]
        norm=(features**2).sum(-1)
        for j in range(4):
            t=k+j
            a=schedule[:,t]
            g=(a>=2).astype(int)
            pair=g*2
            f=x[:,t]
            h=(w@f[...,None])[...,0]
            local=inner(u,f)
            residual=y[:,t]-local
            take=np.column_stack((np.ones(n,int),pair))
            active=h[i[:,None],take]
            err=residual[i[:,None],take]
            ht=active.transpose(0,1,3,2)
            now=np.linalg.solve(ht@active+.25*np.eye(2),ht@err[...,None])[...,0].clip(-2,2)
            close(now[:,0],codes[:,t])
            new.append(now[:,0])
            expected=np.empty((n,2,9,4))
            for idx,b in enumerate([0,2]):
                expected[:,idx,:5]=local[:,b,None]+issued[:,j]@h[:,b].swapaxes(-1,-2)
                expected[:,idx,5]=local[:,b]+inner(f[:,b],direct_packet[:,j,idx])
                if k>=B:
                    frozen_h=(fixed[1][:,b]@f[:,b,:,:,None])[...,0]
                    expected[:,idx,6]=inner(fixed[2][:,b],f[:,b])+inner(frozen_h,main[:,j,None])
                else:expected[:,idx,6]=expected[:,idx,0]
                expected[:,idx,7]=local[:,b]
                expected[:,idx,8]=local[:,b]+inner(h[:,b],now[:,0,None])
            close(expected,p[:,t])
            # Only the endpoint observed in this tick can train its direct weights.
            phi=f[i,pair,:,:,None]*features[:,None,None,:]
            direct_err=y[i,t,pair]-expected[i,g,5]
            delta=.16*direct_err/(1+(phi**2).sum((2,3)))
            direct[i,j,g]=(direct[i,j,g]+delta[:,:,None,None]*phi).clip(-2,2)
            upper_err=err-inner(active,alt[:,j,None,None,:])
            back=(active*upper_err[...,None]).sum((1,2))/(.25+(active**2).sum((1,2,3)))[:,None]
            for weights,e in [(shared,now[:,0]-main[:,j]),(joint,back)]:
                ix=slice(2*j,2*j+2)
                weights[:,ix]=(weights[:,ix]+.16*e[...,None]*features[:,None,:]/(1+norm[:,None,None])).clip(-2,2)
            source=np.take([1,0,0,1],a)
            target=take[i,1-source]
            z=now[i,source]
            feature=z[:,None,:,None]*f[i,target,:,None,:]
            error=residual[i,target]-inner(h[i,target],z[:,None])
            d=.16*error/(1+(feature**2).sum((2,3)))
            w[i,target]=(w[i,target]+feature*d[...,None,None]).clip(-2,2)
            for ix in [1,pair]:
                u[i,ix]=(u[i,ix]+.01*residual[i,ix,:,None]*f[i,ix]).clip(-2,2)
        hist=np.concatenate([np.stack(new[::-1],axis=1),hist[:,:12]],axis=1)
        prev=main
    snap(N)
    print('Independent replay of every prediction and snapshot, max absolute difference',peak)

if __name__=='__main__':
    mask()
    replay(check_records())
