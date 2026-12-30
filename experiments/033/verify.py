"""Independent vectorized replay of tick order, competing forecasts and updates."""
import json
import numpy as np
from run import BASE,SEEDS,WORLDS,N,TICKS,SRC,DST,world,predict,load,probes
from score import measure,summary

err=0.
def check(x,y):
    global err
    diff=np.max(np.abs(x-y))
    err=max(err,diff)
    assert diff<8e-7,diff

def audit(a):
    s=int(a['seed'])
    for k,v in world(s,str(a['name'])).items():np.testing.assert_array_equal(a[k],v)
    for k,v in predict(**a).items():np.testing.assert_array_equal(a[k],v)
    d=a['schedule'].reshape(-1,32)
    assert (np.sort(d[:128])==np.arange(32)//16).all() and (np.sort(d[128:])==np.arange(32)//8).all()
    if s!=83300:return
    # Perturb every outcome of the recipient group C at one switch, and all future inputs.
    t=int(np.where(np.diff(a['sign'][:,0][8192:])!=0)[0][0])+8193
    y=a['y'].copy()
    y[t,8:]=77
    y[t+1:]=0
    b=predict(**{**a,'y':y})
    i=12288+10*(t-8192)
    assert np.array_equal(a['pred'][:i],b['pred'][:i])
    assert np.array_equal(a['pred'][i+np.array([2,4,6,8])],b['pred'][i+np.array([2,4,6,8])])
    b=predict(**{**a,'v':a['v']*0,'inverted':a['inverted']*0})
    assert np.array_equal(a['state'],b['state'])
    assert np.array_equal(a['train'][:,:7],b['train'][:,:7])
    for p,q in zip(probes(a),probes(b)):assert np.array_equal(p[:,:6,:7],q[:,:6,:7])


def replay(batch):
    n=len(batch)
    I=np.arange(n)
    def data(k):return np.stack([a[k] for a in batch])
    x=data('x').reshape(n,N,3,4,2)
    y=data('y').reshape(n,N,3,4)
    inverse=data('inverted').reshape(n,N,3,4)
    w=data('init').reshape(n,3,4,2).copy()
    init=w.copy()
    truth=data('v').reshape(w.shape)
    base,fast,fixed=[np.zeros_like(w) for _ in range(3)]
    direct=np.zeros((n,4,4,2,8))
    schedule=data('schedule')
    train,raw,pack,checkpoint=map(data,['train','pred','codes','state'])
    j=0
    def inner(a,b):return np.einsum('...k,...k->...',a,b)
    def pool(err,f,weights):
        h=inner(weights,f)
        return np.clip(inner(h,err)/(.25+inner(h,h)),-2,2)
    def apply(route,e):
        return np.einsum('nqijk,nqk->nqij',direct[I[:,None],route],e)
    for t in range(N):
        if t%1024==0:
            saved=np.concatenate([z.reshape(n,-1) for z in (base,w,fast,fixed,direct)],axis=1)
            check(saved,checkpoint[:,t//1024])
        if t==4096:old=base[:,0].copy(),w[:,0].copy()
        m=10 if t>=8192 else (6 if 3072<=t<5120 else 0)
        path=np.column_stack((schedule[:,t],np.broadcast_to(np.arange(m)%6,(n,m))))
        a=I[:,None]
        src=SRC[np.c_[schedule[:,t],np.broadcast_to(np.arange(m),(n,m))]]
        dst=DST[np.c_[schedule[:,t],np.broadcast_to(np.arange(m),(n,m))]]
        if m==10:path[:,7:]=[4,5,4,5]
        f=x[a,t,src]
        g=x[a,t,dst]
        obs=y[a,t,src]
        if m==10:
            obs[:,7:9,0]=inverse[:,t,[0,2],0]
            obs[:,9:]=inverse[:,t,[0,2]]
        r=obs-inner(base[a,src],f)
        h=pool(r,f,w[a,src])
        prev=x[a,t-1,src] if t else np.zeros_like(f)
        stale=pool(y[a,t-1,src]-inner(base[a,src],prev),prev,w[a,src])
        random=pool(r,f,init[a,src])
        known=pool(r,f,truth[a,src])
        e=(f*r[...,None]).reshape(n,m+1,8)
        flat=apply(path.clip(max=3),e)
        via=flat.copy()
        if m:
            route=path[:,5:]
            mid=apply(np.where(route==4,0,3),e[:,5:])*.5
            via[:,5:]=apply(np.where(route==4,2,1),mid.reshape(n,m-4,8))
            flat[:,5:]=0
        local=inner(base[a,dst],g)
        current=inner(w[a,dst],g)
        shared=local+current*h[...,None]
        original=shared.copy()
        if t>=4096:
            original=np.where((dst==0)[...,None],inner(old[0][:,None],g)+inner(old[1][:,None],g)*h[...,None],shared)
        answers=np.stack([shared,original,local+current*stale[...,None],local+inner(fixed[a,dst],g)*random[...,None],
            local+inner(flat,g),local+inner(via,g),inner(fast[a,dst],g),local+inner(truth[a,dst],g)*known[...,None],
            local,np.zeros_like(local)],axis=2)
        check(answers[:,0],train[:,t])
        if m:
            check(answers[:,1:],raw[:,j:j+m])
            check(np.stack([h,stale,random,known],axis=2)[:,1:],pack[:,j:j+m])
            j+=m
        dest=dst[:,0]
        target=y[I,t,dest]
        def update(bank,ix,features,error,rate):
            delta=rate*error/(1+inner(features,features))
            bank[I,ix]=(bank[I,ix]+delta[...,None]*features).clip(-2,2)
        for bank,code,idx in [(w,h,0),(fixed,random,3)]:
            update(bank,dest,g[:,0]*code[:,0,None,None],target-answers[:,0,idx],.16)
        phi=g[:,0,:,:,None]*e[:,0,None,None,:]
        d=schedule[:,t]
        update(direct.reshape(n,4,4,16),d,phi.reshape(n,4,16),target-answers[:,0,4],.16)
        for ix in [dest,src[:,0]]:
            for bank,rate in [(base,.02),(fast,.8)]:
                v=x[I,t,ix]
                update(bank,ix,v,y[I,t,ix]-inner(bank[I,ix],v),rate)
    check(np.concatenate([z.reshape(n,-1) for z in (base,w,fast,fixed,direct)],axis=1),checkpoint[:,-1])
    assert j==53248


if __name__=='__main__':
    results=json.loads((BASE/'summary.json').read_text())
    assert len(list((BASE/'runs').glob('*.npz')))==40
    for seed in SEEDS:
        left,right=[world(seed,name) for name in WORLDS]
        for key in ['x','b','v','noise','init','schedule']:
            np.testing.assert_array_equal(left[key],right[key])
        assert (left['sign']==left['sign'][:,:1]).all()
        assert (right['sign']!=right['sign'][:,:1]).any()
        np.testing.assert_array_equal(left['y'][:,0],right['y'][:,0])
        for a in (left,right):
            np.testing.assert_allclose((a['y']+a['inverted'])/2,
                                       np.einsum('tik,ik->ti',a['x'],a['b'])+a['noise'],atol=1e-14)
    for world_name in WORLDS:
        records=[load(s,world_name) for s in SEEDS]
        for a in records:audit(a)
        assert summary([measure(a) for a in records],world_name)==results[world_name]
        for a,row in zip(records,results[world_name]['rows']):
            mask=np.flatnonzero(a['sign'][8192:,0]!=a['sign'][8191:-1,0])
            assert len(mask)==row['Switch']['n']
            for k,d in enumerate([2,0]):
                prediction=a['pred'][12288+mask*10+4+k].astype(float)
                loss=((prediction-a['y'][8192+mask,None,4*d:4*d+4])**2).sum((0,2))
                np.testing.assert_allclose(1-loss/loss[8],row['Switch']['saved'][k],atol=1e-12)
        print('records verified',world_name,flush=True)
        replay(records)
        print('independent replay',world_name,err,flush=True)
        del records
