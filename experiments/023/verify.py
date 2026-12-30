"""Reconstruct issued messages, proposals, comparisons and causal interventions."""
import json
import sys
import numpy as np
from pm8.unit import bias,features,quant
from run import BASE,SEEDS,DOMAINS,METHODS,B,CUT,SIZE,world,records,simulate
from score import load,summarize
from diagnose import weights,summarize as summary

same=np.testing.assert_array_equal
close=np.testing.assert_allclose


def check_world(s,transfer):
    assert len(s['y'])==(SIZE if transfer else CUT)
    for k in ('ls','hs'):
        assert np.all(s[k].prod(1)==(-1 if transfer else 1))
        assert len(np.unique(s[k],axis=0))==32
    for k,code in [('ls','a'),('hs','b')]:
        signs=s[k]
        pair=np.flatnonzero(s[code].any(0))
        assert len(pair)==2
        a,b=(signs[:,0]==signs[:,1]),(signs[:,2]==signs[:,3])
        x=np.zeros_like(s[code])
        if k=='ls':
            for v in [a,b]:
                x[np.arange(len(x)),pair[(~v).astype(int)]]+=.5
        else:
            x[np.arange(len(x)),pair[(a!=b).astype(int)]]=np.where(a,1.,-1.)
        assert np.array_equal(x,s[code]) or np.array_equal(x[:,pair[::-1]],s[code][:,pair])
    same(s['end'][5:],s['last']-s['phase'])
    assert s['end'].min()>=5 and np.all(np.diff(s['end'])>0)
    for field,target in [('x','informed'),('clean','truth')]:
        v=sum(s[field][s['end']-k]*s['a'][s['end'],k,None] for k in range(6))
        y=sum(v[5-j:len(v)-j]*s['b'][:,j,None] for j in range(6))
        close(y,s[target],atol=1e-12)


def previous(x):
    # Independently compute explicit sums for the twelve earlier responses.
    pad=np.pad(x,[(12,0)]+[(0,0)]*(x.ndim-1))
    return sum(pad[i:i+len(x)] for i in range(12))


def histories(z):
    h=np.pad(z,[(5,0)]+[(0,0)]*(z.ndim-1))
    return np.stack([h[5-i:len(h)-i] for i in range(6)],axis=1)


def replay(a,s,m,label):
    n=len(s['y'])
    training=label=='train'
    endpoints=s['last'][:,None]-np.arange(6)
    lo=s['lo'][endpoints]
    x=s['x'][endpoints[:,:,None]-np.arange(6)]
    sel=a[label+'_phase'][:,m].astype(int)
    outputs=a[label+'_pred']
    maps=a['states'][m]
    z=np.empty((n,6,x.shape[-1]))
    up=np.empty((n,6))
    iterations=range(24) if training else [24]
    for i in iterations:
        t=slice(i*B,(i+1)*B) if training else slice(None)
        if i:
            w=weights(maps[i-1,0],lo[t].reshape(-1,6)).reshape(-1,6,6)
            up[t]=weights(maps[i-1,1],s['hi'][t])
        else:
            w=np.full((B,6,6),1/6)
            up[t]=1/6
        z[t]=quant((w[:,:,:,None]*x[t]).sum(2))
        if training:
            q=lo[t][np.arange(B),sel[t]]
            now=weights(maps[i,0],q)
            close((now**2).sum(1).mean(),1/6,atol=1e-10)
            y=s['y'][t]
            ret=sum(up[t][j:B-5+j,j,None]*y[j:B-5+j] for j in range(6))
            codes=np.rint((quant(ret/np.sqrt((ret**2).mean()))+3)*10.5).astype('u1')
            same(codes,a['ret'][m,i])
    actual=histories(z[np.arange(n),sel])
    close((up[:,:,None]*actual).sum(1),outputs[:,m],atol=1e-6)
    h=histories(z)
    prop=(up[:,:,None,None]*h).sum(1)
    if m<2:
        losses=previous(((prop-s['y'][:,None])**2).mean(-1))
        close(losses[np.arange(n),(sel-m)%6],losses.min(1),atol=1e-9)
    else:
        same(sel,s['random' if m==2 else 'phase'])
    if m==0:
        close(prop,a[label+'_proposal'],atol=1e-6)
        X=previous(prop@prop.transpose(0,2,1))
        rhs=previous((prop*s['y'][:,None]).sum(2))
        coef=np.linalg.solve(X+.1*np.eye(6),rhs[:,:,None])
        close((coef*prop).sum(1),outputs[:,6],atol=1e-6)
        after=slice(12*B,None) if training else slice(None)
        old=weights(maps[11,1],s['hi'][after])
        close((old[:,:,None]*actual[after]).sum(1),outputs[after,7],atol=1e-6)
    if m in (0,2):
        j=1 if m==0 else 0
        for i in iterations:
            t=slice(i*B,(i+1)*B) if training else slice(None)
            if i:
                st=maps[i-1,1]
                code=bias(quant((features(s['hi'][t])-st[:27])@st[27:81].reshape(27,2)))
                wt=code@a['coef'][j,i-1].reshape(3,36)
                p=(wt[:,:,None]*h[t].reshape(len(wt),36,-1)).sum(1)
                close(p,outputs[t,4+j],atol=1e-6)
            else:
                assert not outputs[t,4+j].any()


def verify(seed):
    for d in DOMAINS:
        train,test=world(seed,d)
        a=load(seed,d)
        assert a['seed']==seed
        for k,v in records(train,test).items():
            assert np.isfinite(v).all()
            same(a[k],v)
        for label,s in [('train',train),('test',test)]:
            check_world(s,label=='test')
            same(a[label+'_truth'],s['phase'])
            same(a[label+'_target'],s['y'])
            close(a[label+'_pred'][:,8],s['informed'],atol=1e-6)
            assert not a[label+'_pred'][:,9].any()
            for m in range(4):
                replay(a,s,m,label)
        # On transfer no label other than past outcomes reaches Search.
        alt=dict(test,phase=(test['phase']+1)%6,truth=-test['truth'],y=test['y'].copy())
        cut=2077
        alt['y'][cut:]*=-1
        r=simulate(train,alt,'search')
        same(a['states'][0],r['train_states'])
        for key,j in [('pred',0),('old',7),('soft',6)]:
            same(r['test_'+key][:cut+1],a['test_pred'][:cut+1,j])
        same(r['test_phase'][:cut+1],a['test_phase'][:cut+1,0])
        assert (r['test_phase'][cut+1:]!=a['test_phase'][cut+1:,0]).any()
        same(r['test_proposal'],a['test_proposal'])
        early=dict(train,y=train['y'].copy())
        i=10*B+317
        early['y'][i:]+=1.4
        p=simulate(early,test,'search')
        same(a['states'][0,:10],p['train_states'][:10])
        same(p['train_pred'][:i+1],a['train_pred'][:i+1,0])
        assert (p['train_states'][10]!=a['states'][0,10]).any()


if __name__=='__main__':
    if len(sys.argv)>1:
        verify(int(sys.argv[1]))
    else:
        assert len(list((BASE/'runs').glob('*.npz')))==40
        for d in DOMAINS:
            r=json.loads((BASE/'summary.json').read_text())['results'][d]
            assert r==summarize(d)
            assert r['passed'] and r['clock_ok']
            assert summary(d)==json.loads((BASE/'diagnostic.json').read_text())[d]
            for j,seed in enumerate(SEEDS):
                a=load(seed,d)
                y=a['test_target'][5:]
                s=1-np.linalg.norm(a['test_pred'][5:]-y[:,None],axis=(0,2))**2/np.linalg.norm(y)**2
                close(s,r['phases'][j][4][1:11],atol=1e-10)
                close((a['test_phase'][5:,0]==a['test_truth'][5:]).mean(),r['phases'][j][4][11])
        print('Verified 40 archives, phase decisions, controls, transfer and diagnostic')
