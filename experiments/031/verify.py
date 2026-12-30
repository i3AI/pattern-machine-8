"""Independent replay, probe interventions, masks, loss and archived state checks."""
import json
import numpy as np
from run import (BASE,SEEDS,CELLS,DST,SRC,METHODS,B,N,TICKS,WINDOWS,
                 load,execute,predict,pairs)
import diagnose
from score import summary,measure
same=np.testing.assert_array_equal


def close(x,y,tol=1e-10):
    np.testing.assert_allclose(x,y,rtol=tol,atol=tol)


def audit(s,cell,a,r):
    for k,v in execute(s,*cell).items():same(v,a[k])
    z=a['schedule']
    assert not z[:B].any()
    same(z[B:].reshape(-1,64).sum(1),32)
    assert np.isfinite(a['pred']).all() and abs(a['codes']).max()<=31
    x=a['x']
    assert abs(x).max()<=7
    same(a['pred'][:2048,:,0],a['pred'][:2048,:,1])
    same(a['pred'][:2048,:,0],a['pred'][:2048,:,2])
    same(a['pred'][:,:,7],0.)
    same(a['states'][8:,24:30],np.tile(a['states'][8,6:12],(17,1)))
    same(a['states'][8:,126:],np.tile(a['states'][8,:6],(17,1)))
    with np.load(diagnose.file(s,*cell)) as f:
        for k,v in diagnose.diagnose(a).items():same(v,f[k])
    # Independent source calls. Erase everything except one source at every
    # probe, leaving the training stream intact. Even Stale is source-only.
    if s==SEEDS[0]:
        train=pairs(x,z)
        for i in range(3):
            q=np.zeros_like(x)
            q[:,i]=x[:,i]
            changed=predict(a['init'],z,train,q)
            same(changed['states'],a['states'])
            same(changed['pred'][:,SRC==i],a['pred'][:,SRC==i])
            same(changed['loss'][:,:,:6],a['loss'][:,:,:6])
        # A new measured pair at the query time cannot affect the pre-update probe.
        t=2*B+65
        train[t:]*=-1
        changed=predict(a['init'],z,train,x)
        same(changed['pred'][TICKS<=t],a['pred'][TICKS<=t])
        same(changed['loss'][:t],a['loss'][:t])
    for k,(i,j) in WINDOWS.items():
        ids=(TICKS>=i)&(TICKS<j)
        same(TICKS[ids],np.arange(i,j))
        d=a['pred'][ids].astype(float)
        y=x[i:j,DST,:].astype(float)*.3
        mse=np.mean((d-y[:,:,None])**2,axis=(0,3))
        close(mse,r[k]['mse'])
        saving=1-mse/(y*y).mean((0,2))[:,None]
        close(np.vstack([saving,np.minimum(saving[0],saving[1]),saving[2:].min(0)]),r[k]['saved'])
        # Both directed predictions on the exposed pair agree with the isolated probes.
        fwd=np.where(z[i:j],4,3)
        rev=np.where(z[i:j],5,2)
        jj=np.arange(j-i)
        for h,ix in enumerate([fwd,rev]):
            rec=((d[jj,ix]-y[jj,ix,None,:])**2).mean(2)
            close(rec,a['loss'][i:j,h],1e-6)


def independent(records):
    """Batch all lifetimes. Reconstruct the delta rule using NumPy only."""
    n=len(records)
    idx=np.arange(n)
    x=np.stack([a['x'] for a in records]).astype(float)*.3
    schedule=np.stack([a['schedule'] for a in records])
    init=np.stack([a['init'] for a in records])
    w=init[:,0].copy()
    anchor=w.copy()
    free=w.copy()
    sender=init[:,1].copy()
    edge=np.zeros((n,2,3,3))
    up=edge.copy()
    down=edge.copy()
    pred=np.stack([a['pred'] for a in records])
    codes=np.stack([a['codes'] for a in records])
    ref=np.stack([a['states'] for a in records])
    loss=np.stack([a['loss'] for a in records])
    ticks=dict(zip(TICKS,range(len(TICKS))))
    prev=np.zeros((n,3,2))
    old=np.zeros((n,3,2))
    def dot(m,v):
        return np.einsum('...ij,...j->...i',m,v).clip(-2.1,2.1)
    def emit(m,v):
        return np.rint(np.einsum('...ij,...i->...j',m,v)/.1).clip(-31,31)*.1
    def delta(y0,y1,z):
        return (.16/(1+(z*z).sum(-1)))[...,None,None]*(y0-y1)[...,None]*z[...,None,:]
    worst=0.
    for t in range(N+1):
        if t==B:old=w[:,0].copy()
        if t%1024==0:
            state=np.column_stack([a.reshape(n,-1) for a in (w,anchor,free,sender,edge,up,down,old)])
            close(state,ref[:,t//1024],1e-7)
        if t==N:break
        i=schedule[:,t]
        j=i+1
        view=x[:,t]
        a,b=view[idx,i],view[idx,j]
        c=emit(w,view)
        # Predictions on the active pair, including all members of each control family.
        ab=dot(w[idx,j],c[idx,i])
        ba=dot(w[idx,i],c[idx,j])
        fa,fb=emit(sender[idx,i],a),emit(sender[idx,j],b)
        fab,fba=dot(free[idx,j],fa),dot(free[idx,i],fb)
        z=edge[idx,i]
        rab,rba=dot(z,a),dot(z.transpose(0,2,1),b)
        wab,wba=dot(up[idx,i],a),dot(down[idx,i],b)
        aa,bb=emit(anchor[idx,i],a),emit(anchor[idx,j],b)
        aab,aba=dot(anchor[idx,j],aa),dot(anchor[idx,i],bb)
        prior=np.where((i==0)[:,None],dot(old,c[idx,j]),ba) if t>=B else ba
        p=np.stack([ab,ab,aab,fab,rab,wab,dot(w[idx,j],prev[idx,i]),np.zeros_like(a)],1)
        q=np.stack([ba,prior,aba,fba,rba,wba,dot(w[idx,i],prev[idx,j]),np.zeros_like(b)],1)
        state_loss=np.stack([((p-b[:,None])**2).mean(2),((q-a[:,None])**2).mean(2)],1)
        worst=max(worst,float(abs(state_loss-loss[:,t]).max()))
        if t in ticks:
            h=ticks[t]
            same(np.rint(c*10),codes[:,h])
            close(dot(w[:,DST],c[:,SRC]),pred[:,h,:,0],1e-6)
            if t>=B:close(dot(old,c[:,2]),pred[:,h,1,1],1e-6)
            for r,links in [(4,edge),(5,up)]:
                f=dot(links[:,0],view[:,0])
                rev=down if r==5 else edge.transpose(0,1,3,2)
                g=dot(rev[:,1],view[:,2])
                round4=lambda v:np.rint(v/.3).clip(-7,7)*.3
                close(dot(links[:,1],round4(f)),pred[:,h,0,r],1e-6)
                close(dot(rev[:,0],round4(g)),pred[:,h,1,r],1e-6)
        prev=c
        w[idx,i]=(w[idx,i]+delta(a,ba,c[idx,j])).clip(-2,2)
        w[idx,j]=(w[idx,j]+delta(b,ab,c[idx,i])).clip(-2,2)
        anchor[idx,i]=(anchor[idx,i]+delta(a,aba,bb)*((i!=1)|(t<B))[:,None,None]).clip(-2,2)
        anchor[idx,j]=(anchor[idx,j]+delta(b,aab,aa)*((j!=1)|(t<B))[:,None,None]).clip(-2,2)
        for h,u,v in [(i,a,emit(free[idx,j],b-fab)),(j,b,emit(free[idx,i],a-fba))]:
            sender[idx,h]=(sender[idx,h]+delta(v,0,u).transpose(0,2,1)).clip(-2,2)
        free[idx,i]=(free[idx,i]+delta(a,fba,fb)).clip(-2,2)
        free[idx,j]=(free[idx,j]+delta(b,fab,fa)).clip(-2,2)
        edge[idx,i]=(z+.5*(delta(b,rab,a)+delta(a,rba,b).transpose(0,2,1))).clip(-2,2)
        up[idx,i]=(up[idx,i]+delta(b,wab,a)).clip(-2,2)
        down[idx,i]=(down[idx,i]+delta(a,wba,b)).clip(-2,2)
    assert worst<2e-6,worst
    print('Max absolute discrepancy in training loss',worst)


if __name__=='__main__':
    report=json.loads((BASE/'summary.json').read_text())
    extra=json.loads((BASE/'diagnostic.json').read_text())
    records=[]
    for cell in CELLS:
        key=' '.join(cell)
        r=report[key]
        assert extra[key]==diagnose.summary(cell)
        rows=[]
        for s,row in zip(SEEDS,r['rows'],strict=True):
            a=load(s,*cell)
            audit(s,cell,a,row)
            if cell[1]=='weak':
                q=load(s,cell[0],'ordinary')
                same(q['x'][:,[0,2]],a['x'][:,[0,2]])
                for field in ['init','schedule','mix','shared']:same(a[field],q[field])
            rows.append(measure(a))
            records.append(a)
        assert r==summary(rows)
        vals=np.array([row['Final']['saved'][6] for row in rows])
        ids=np.random.default_rng(831).choice(20,(20000,20))
        for name,interval in r['contrast'].items():
            gain=vals[:,0]-vals[:,METHODS.index(name)]
            close(interval,[gain.mean(),*np.percentile(gain[ids].mean(1),[2.5,97.5])])
        print('Verified',key,flush=True)
    assert len(records)==80
    independent(records)
    print('All 80 lifetimes passed replay, interventions, mask and independent update checks.')
