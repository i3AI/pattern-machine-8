"""Regenerate archives and independently check timing, fitted parameters and calculations."""
import json
import sys
import numpy as np
from pm8.unit import quant,features,bias,ridge
from score import load,masks,summarize
from diagnose import candidates,summarize as diagnostic
from run import BASE,N,B,CUT,SIZE,DOMAINS,SEEDS,TESTS,prior,learn,read,records,context,HORIZON

same=np.testing.assert_array_equal
close=np.testing.assert_allclose


def past(v):
    h=np.pad(v,[(5,0)]+[(0,0)]*(v.ndim-1))
    return np.stack([h[5-j:len(h)-j] for j in range(6)],1)


def check_masks(a):
    m=masks(a)
    times=np.flatnonzero(m['switch'])
    assert len(times)>0
    found=[]
    for t,end in zip(times,np.r_[times[1:],SIZE]):
        assert a['test_truth'][t-1]!=a['test_truth'][t]
        for i in range(t,end):
            if i-int(a['test_age'][i])>=t:
                found.append(i)
                break
    same(found,np.flatnonzero(m['first']))
    assert not np.any(m['settled']&m['early'])
    assert m['all'].sum()==4091 and m['late'].sum()==1952 and m['reversed'].sum()==2048


def check_training(a,s,base):
    n=np.arange(CUT).reshape(N,B)
    losses=((base['proposal']-s['y'][:,None])**2).mean(2)
    ids=n[:,:-16]
    wanted=sum(losses[ids+k] for k in range(5,17))
    same(wanted.argmin(2),a['labels'])
    for key,k in [('expect',0),('instant',2)]:
        obs=quant(a['train_obs'].astype(float))
        f=features(obs[:,k:])
        size=f.shape[1]
        for i,state in enumerate(a[key]):
            train=ids[max(0,i-3):i+1].ravel()
            code=quant((f[train]-state[:size])@state[size:3*size].reshape(size,2))
            label=a['labels'][max(0,i-3):i+1].ravel()
            close(ridge(bias(code),np.eye(6)[label]),state[-18:].reshape(3,6),atol=1e-10)
    same(base['search'],a['train_phase'][:,1])
    same(a['train_phase'][:B,2],a['train_phase'][:B,1])
    close(a['train_pred'][:B,0],a['train_pred'][:B,1],atol=1e-6)
    assert not a['train_pred'][:12*B,8:10].any()


def check_test(a,base,test,seed,idx):
    p=a['test_pred'][idx]
    address=a['test_phase'][idx]
    gates=a['test_gates'][idx]
    obs=context(seed,test['phase'],True,TESTS[idx])
    same(obs[:-1,2:],obs[1:,:2])
    same(obs.astype('f'),a['test_obs'][idx])
    same(address[:,1],base['search'])
    for key,k,j in [('expect',0,2),('instant',2,3)]:
        f=features(obs[:,k:])
        state=a[key][-1]
        n=f.shape[1]
        code=bias(quant((f-state[:n])@state[n:3*n].reshape(n,2)))
        same((code@state[-18:].reshape(3,6)).argmax(1),address[:,j])
    for j,k in enumerate([2,4,6]):
        delta=(((p[:,k]-test['y'])**2-(p[:,1]-test['y'])**2).mean(1))
        v=np.r_[a['train_tail'][j],delta]
        diff=sum(v[l:l+SIZE] for l in range(HORIZON))
        # Prediction arrays are single precision. Use exact losses in the archive replay.
        assert np.all((diff<0)==gates[:,j]) or np.max(np.abs(diff[(diff<0)!=gates[:,j]]))<1e-4
        if j==0:
            close(a['test_cost'][idx],diff,atol=1e-4)
            same(address[:,0],np.where(gates[:,0],address[:,2],address[:,1]))
        else:
            same(p[:,k+1],np.where(gates[:,j,None],p[:,k],p[:,1]))
    z=base['z']
    for j,k in enumerate([0,1,2,3,0,1,0]):
        out=[0,1,2,3,8,9,10][j]
        upper=base['old'] if out in (8,9) else base['upper']
        lag=test['phase'] if out==10 else address[:,k]
        selected=z[np.arange(SIZE),lag]
        close((past(selected)*upper[:,:,None]).sum(1),p[:,out],atol=1e-6)
    theta=np.arctan2(obs[:,3],obs[:,2])-np.arctan2(obs[:,1],obs[:,0])
    arg=theta[:,None]*np.arange(1,4)
    for k,name,f in [(4,'direct',bias(features(obs))),(6,'compass',bias(np.c_[np.sin(arg),np.cos(arg)]))]:
        coeff=f@a[name][-1].reshape(6,-1).T
        value=(z*coeff[:,:,None]).sum(1)
        close((past(value)*base['upper'][:,:,None]).sum(1),p[:,k],atol=1e-6)
    assert not p[:,-1].any()


def verify(seed):
    for d in DOMAINS:
        a=load(seed,d)
        assert a['seed']==seed
        for k,v in records(seed,d).items():
            assert np.isfinite(v).all()
            same(a[k],v)
        train,test=prior.world(seed,d)
        (t,u),saved=learn(train,test)
        original=prior.simulate(train,test,'search')
        same(original['train_states'],a['states'])
        same(original['test_pred'],a['test_pred'][0,:,1])
        same(original['test_old'],a['test_pred'][0,:,9])
        for src,prefix in [(train,'train_'),(test,'test_')]:
            same(src['y'],a[prefix+'target'])
            same(src['phase'],a[prefix+'truth'])
            same(np.abs(src['b']).argmax(1),a[prefix+'age'])
        check_masks(a)
        check_training(a,train,t)
        same(a['test_pred'][0,:1024],a['test_pred'][2,:1024])
        same(a['test_obs'][0,3073:],a['test_obs'][2,3073:])
        for j in range(3):
            check_test(a,u,test,seed,j)
        z,up=candidates(test,a['states'][-1])
        same(z,u['z'])
        close(up,u['upper'],atol=1e-12)
        # Change all outcomes at and beyond a cut. Proposals and map states cannot depend on them.
        i=1533
        y=test['y'].copy()
        y[i:]*=-1
        alt=dict(test,y=y)
        (_,b),refit=learn(train,alt)
        same(refit['states'],saved['states'])
        same(b['proposal'],u['proposal'])
        obs=context(seed,test['phase'],True,'linked')
        x=read(obs,b,a,test['phase'],a['train_tail'])
        same(x['pred'][:i+1],a['test_pred'][0,:i+1])
        same(x['phase'][:i+1],a['test_phase'][0,:i+1])
        assert (x['phase'][i+1:,1]!=a['test_phase'][0,i+1:,1]).any()
        # Hidden phases used only for Oracle after constructing the observed context.
        alt=read(obs,u,a,(test['phase']+1)%6,a['train_tail'])
        same(alt['pred'][:,:10],a['test_pred'][0,:,:10])
        same(alt['gates'],a['test_gates'][0])


if __name__=='__main__':
    if len(sys.argv)>1:
        verify(int(sys.argv[1]))
    else:
        assert len(list((BASE/'runs').glob('*.npz')))==40
        for d in DOMAINS:
            r=json.loads((BASE/'summary.json').read_text())['results'][d]
            assert r==summarize(d)
            assert not r['passed'] and not r['simpler']
            diag=json.loads((BASE/'diagnostic.json').read_text())['results'][d]
            assert diag==diagnostic(d)
            for j,s in enumerate(SEEDS):
                a=load(s,d)
                x=np.array(r['seeds'][j])
                close(diag['records'][j]['metrics'][0],[x[0,1,15],x[0,2,3],x[0,0,3]],atol=1e-6)
                for k,mask in enumerate(masks(a).values()):
                    y=a['test_target'][mask]
                    saved=1-np.linalg.norm(a['test_pred'][:,mask]-y[:,None],axis=(1,3))**2/np.linalg.norm(y)**2
                    close(saved,x[:,k,1:13],atol=1e-10)
        print('40 archives, all transfer masks, onset, gate and diagnosis verified')
