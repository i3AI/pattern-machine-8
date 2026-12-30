"""Independent batched replay. Reconstruct each design matrix in receiver order."""
import json
import numpy as np
from run import BASE,SEEDS,CASES,load


def physics(items,case):
    rng=[np.random.default_rng([int(a['seed']),39,CASES.index(case)]) for a in items]
    if case=='Springs':
        noise=[]
        for a,r in zip(items,rng):
            drive=r.normal(0,.027,(16896,12))
            pos=a['position']
            # Check the full recorded recurrence by second differences after warmup.
            x=pos[1:-1]
            k=np.where((np.arange(2,16384)>=4096)&(np.arange(2,16384)<12288),.08,.19)
            force=(x[:,np.arange(12)-1]+x[:,(np.arange(12)+1)%12]-2*x)*k[:,None]-.03*x
            np.testing.assert_allclose(np.diff(pos,axis=0)[1:],.975*np.diff(pos,axis=0)[:-1]+force+drive[514:],atol=1e-12)
            np.testing.assert_array_equal(x.shape,(16382,12))
            np.testing.assert_array_equal(a['raw'],pos+r.normal(0,.02,pos.shape))
    else:
        site=np.array([r.integers(48) for r in rng])
        np.testing.assert_array_equal(site,[a['site'] for a in items])
        occ=np.stack([r.permutation(48)<19 for r in rng])
        cells=np.stack([np.unpackbits(a['cells'],axis=1) for a in items])
        assert np.all(cells.sum(-1)==19)
        for t in range(-512,16384):
            if t%512==0:coins=np.stack([r.random((512,48)) for r in rng])
            slow=(site+24*(4096<=t<12288))%48
            move=(coins[:,t%512]<np.where(np.arange(48)==slow[:,None],.22,.9))&occ&~occ[:,(np.arange(48)+1)%48]
            occ=occ^move^move[:,np.arange(48)-1]
            if t>=0:assert np.array_equal(occ,cells[:,t])
        np.testing.assert_array_equal(np.stack([a['raw'] for a in items]),cells.reshape(20,16384,12,4).mean(-1)*2-1)


def solve(g,b):
    return np.linalg.solve(g+np.eye(g.shape[-1]),b[...,None])[...,0]


def replay(items):
    stream=[]
    for a in items:
        p=a['perm']
        assert np.array_equal(np.sort(p),np.arange(12))
        assert np.array_equal(np.sort(a['order'].reshape(4,-1)),np.arange(16384).reshape(4,-1))
        assert a['pred'].shape==(2,12,128,8,121) and np.isfinite(a['pred']).all()
        for s,pr in enumerate(a['priority']):assert sorted([s,*pr])==list(range(12))
        for data in [a['raw'],a['raw'][a['order']]]:
            d=data[:,p].copy()
            u,v=np.argsort(p)[[0,6]]
            d[4096:12288,[u,v]]=d[4096:12288,[v,u]]
            stream.append(d)
    n=len(stream)
    m=n*12
    def get(k):return np.concatenate([a[k] for a in items]).reshape(m,128,-1)
    raw=np.stack(stream)
    expected=get('pred').reshape(m,128,8,121)
    coeff=get('coeff')
    scores=get('score')
    graph=get('links').reshape(m,128,4,3)
    assert (graph>=0).all() and (graph<12).all()
    assert np.all(np.diff(np.sort(graph,axis=-1),axis=-1)>0)
    assert np.all(graph!=np.arange(m)[:,None,None,None]%12)
    pr=np.repeat(np.stack([a['priority'] for a in items]),2,0).reshape(m,11)
    p=np.repeat(np.stack([a['perm'] for a in items]),2,0)
    importance=np.zeros((m,12))
    last=np.full((m,12),-1)
    i=np.arange(m)[:,None]
    rows=np.arange(m)
    g=np.zeros((4,m,12,9,9))
    b=np.zeros((4,m,12,9))
    small=np.zeros((m,5,5))
    sy=np.zeros((m,5))
    full=np.zeros((n,49,49))
    fy=np.zeros((n,49,12))
    peak=0.
    for t in range(128):
        if t in (32,96):p=np.where(p%6==0,6-p,p)
        mat=raw[:,t*128:(t+1)*128]
        hist=np.stack([mat[:,j:j+121,:].transpose(0,2,1) for j in range(4)],-1).reshape(m,121,4)
        x=np.concatenate([np.ones((m,121,1)),hist],axis=2)
        y=mat[:,7:].transpose(0,2,1).reshape(m,121)
        u=solve(small,sy)
        local=np.einsum('mtf,mf->mt',x,u)
        dense=np.column_stack((np.ones(n*121),hist.reshape(n,12,121,4).transpose(0,2,1,3).reshape(-1,48))).reshape(n,121,49)
        f=(dense@np.linalg.solve(full+np.eye(49),fy)).swapaxes(1,2).reshape(m,121)
        full=full*.8+dense.swapaxes(1,2)@dense
        fy=fy*.8+dense.swapaxes(1,2)@mat[:,7:]
        forecasts=[]
        np.testing.assert_allclose(importance,scores[:,t],atol=1e-10)
        ranks=importance[i,pr].copy()
        ages=last[i,pr].copy()
        for j in range(2):
            top=ranks.argmax(1)
            assert np.array_equal(pr[rows,top],graph[:,t,0,j])
            ranks[rows,top]=-np.inf
            ages[rows,top]=129
        assert np.array_equal(pr[rows,ages.argmin(1)],graph[:,t,0,2])
        assert np.array_equal(pr[:,:3],graph[:,t,1])
        pos=p[rows//12,graph[:,t,2,0]]
        assert np.array_equal(pos,(p.ravel()-1)%12)
        assert np.array_equal(p[rows//12,graph[:,t,2,1]],(p.ravel()+1)%12)
        extra=np.nonzero((pr!=graph[:,t,2,:1])&(pr!=graph[:,t,2,1:2]))[1].reshape(m,9)[:,0]
        assert np.array_equal(pr[rows,extra],graph[:,t,2,2])
        assert np.array_equal(graph[:,t,3],graph[:,min(t,32),0])
        for j in range(4):
            c=graph[:,t,j]
            which=(j,i,c)
            a=g[which]
            r=b[which]
            w=solve(a,r)
            w[...,:5]-=solve(a[...,:5,:5],r[...,:5])
            z=np.concatenate([np.tile(x[:,None],(1,3,1,1)),hist[(i//12)*12+c]],axis=-1)
            correction=np.einsum('mktf,mkf->mkt',z,w)
            forecasts.append(local+correction.sum(1))
            if j==0:
                np.testing.assert_allclose(coeff[:,t],np.column_stack((u,w.reshape(m,27))),atol=1e-10)
                benefit=((local-y)**2)[:,None]-(local[:,None]+correction-y[:,None])**2
                importance*=.95
                importance[i,c]=(importance[i,c]+benefit.mean(-1))/2
                last[i,c]=t
                if t==32:old=(u,w.copy())
            g[which]=.8*a+z.swapaxes(-1,-2)@z
            b[which]=.8*r+np.einsum('mktf,mt->mkf',z,y)
        prev=forecasts[0] if t<32 else np.einsum('mtf,mf->mt',x,old[0])+np.einsum('mktf,mkf->mt',z,old[1])
        actual=np.stack([*forecasts,prev,f,local,hist[:,:,-1]],axis=1)
        peak=max(peak,np.abs(actual-expected[:,t]).max())
        assert peak<2e-6,peak
        small=.8*small+x.transpose(0,2,1)@x
        sy=.8*sy+np.einsum('mtf,mt->mf',x,y)
        if t in (32,96):
            # Replace every unavailable peer and all readings after the first issue.
            alt=mat[0].copy()
            c=graph[0,t,0]
            alt[:,np.setdiff1d(np.arange(12),[0,*c])]+=13
            alt[4:]-=9
            own=np.r_[1.,alt[:4,0]]
            val=own@u[0]+sum(np.r_[own,alt[:4,h]]@ww for h,ww in zip(c,coeff[0,t,5:].reshape(3,9)))
            np.testing.assert_allclose(val,actual[0,0,0],atol=1e-10)
    return peak,((expected-raw.reshape(n,128,128,12)[:,:,7:].transpose(0,3,1,2).reshape(m,128,1,121))**2).sum(-1).reshape(len(items),2,12,128,8)


if __name__=='__main__':
    summary=json.loads((BASE/'summary.json').read_text())
    assert len(list((BASE/'runs').glob('*.npz')))==40
    for case in CASES:
        items=[load(s,case) for s in SEEDS]
        physics(items,case)
        errors=[]
        for j in range(0,20,5):
            peak,sse=replay(items[j:j+5])
            print(case,j,peak,flush=True)
            errors.append(sse)
        s=np.concatenate(errors)
        r=summary[case]
        vals=s.sum((2,3))
        np.testing.assert_allclose(1-vals/vals[:,:,6:7],r['seeds']['life'],atol=1e-11)
        joint=[]
        for i,a in enumerate(items):
            near=np.isin(a['perm'],[0,1,5,6,7,11])
            changed=s[i,0,near,80:96].sum((0,1))
            stable=s[i,0,~near][:,[32,96]].sum((0,1))
            final=s[i,0,:,112:].sum((0,1))
            if vals[i,0,0]<vals[i,0,6] and changed[0]<changed[6] and stable[0]<stable[6] and final[4]<final[6]:
                joint.append(int(a['seed']))
            for k,v in [('affected',changed),('stable',stable),('final',final)]:
                np.testing.assert_allclose(1-v/v[6],r['seeds'][k][i][0],atol=1e-11)
        assert joint==r['joint']
        print('Verified',case,len(joint),flush=True)
