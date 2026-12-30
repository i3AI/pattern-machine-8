"""Rebuild all runs, independently check memory access, timing, and comparisons."""
import json,sys
import numpy as np
from pm8.stream import predict
from run import BASE,WORLDS,SEEDS,PROBE,LENGTH,BLOCKS,generate,simulate,counterfactual
from score import load,score,summarize,windows
from diagnose import summarize as diagnostic

same=np.testing.assert_array_equal
close=np.testing.assert_allclose


def grid(v):
    return np.maximum(-32,np.minimum(31,np.round(4*v))).astype(int)


def check_bank(samples,when,source,slots=None,reply=None):
    # Explicitly use only already resolved transitions, from the previous event onward.
    selected={}
    prev=None
    n=0
    offsets=np.arange(5)
    for j,t in enumerate(when):
        if j:
            record=selected[prev]
            val=grid(samples[j]-samples[j-1])/4
            record[1]=min(16,record[1]+1)
            record[2]+=(val-record[2])/record[1]
            record[3]=when[j-1]
        readings=samples[np.maximum(0,j-offsets)]
        key=grid(readings[:-1]-readings[1:]).ravel()
        if selected:
            diff=storage[:n]-key
            sq=(diff*diff).sum(1)
            k=sq.argmin()
        if not selected or sq[k]>25:
            if n==0:
                storage=np.empty((128,len(key)),int)
            k=n if n<128 else min(selected,key=lambda q:(selected[q][1],selected[q][3]))
            n=min(n+1,128)
            selected[k]=[key,0,np.zeros(samples.shape[1]),-1]
            storage[k]=key
        prev=k
        assert selected[k][3]==source[j]
        if slots is not None:
            assert slots[j]==k
        if reply is not None:
            same(grid(selected[k][2])/4,reply[j])


def check(a,d):
    x,t=a['x'],a['times']
    starts=a['starts']
    lens=a['durations']
    same(starts.ravel(),np.r_[0,lens.ravel().cumsum()[:-1]])
    same(lens[:,3],lens[:,4])
    assert a['odd'].reshape(BLOCKS,LENGTH).sum(1).tolist()==[4]*BLOCKS
    changed=np.arange(len(lens))%LENGTH==0
    changed[0]=False
    assert ((lens[changed]>=9)&(lens[changed]<=11)).all()
    assert ((lens[~changed]>=4)&(lens[~changed]<=8)).all()
    shape=a['clean']-a['clean'][:,4:5]
    sign=np.where((np.arange(len(lens))//LENGTH)%2==0,1,-1)
    expected=sign*np.where(a['odd'],-1,1)
    if d=='tone':
        same(shape[:,0,0],sign*5)
        keys=shape[:,1,0]
        assert set(keys)=={-3,-1,1,3}
        results=[np.unique((expected*shape[:,5,0])[keys==k]) for k in set(keys)]
        same(sorted(float(v.item()) for v in results),[-4,-4,4,4])
    else:
        close(np.linalg.norm(shape[:,0],axis=1),3.)
        close(shape[:,0]*expected[:,None],shape[:,5],atol=1e-12)
        close(np.linalg.norm(shape[:,1]-shape[:,0],axis=1),2.)
    # True event times are used only by the last two controls.
    diff=np.sqrt((np.diff(x,axis=0)**2).sum(1))
    history=np.sort(diff[np.arange(64,len(diff))[:,None]-np.arange(1,65)],axis=1)
    same(t,np.flatnonzero(diff[64:]>2*(history[:,31]+history[:,32]))+65)
    ids=np.arange(len(x)-1)
    ix=np.searchsorted(t,ids,side='right')-1
    due=ids[(ix>0)&(ids-t[ix]+1==t[ix]-t[ix-1])]
    same(due,a['due'])
    same(ix[due],a['positions'])
    same(a['down'][due,0],a['messages'][ix[due]])
    same(a['down'][due,2],a['messages'][ix[due]-1])
    outside=np.ones(len(ids),bool)
    outside[due]=False
    assert not a['down'][outside,:5].any()
    assert not a['down'][np.setdiff1d(ids,starts.ravel()[1:]-1),6].any()
    check_bank(x[t],t,a['source'],a['slots'],a['messages'])
    assert (a['fast_source']<ids).all()
    assert (a['direct_source']<due).all()
    assert (a['recent_source']<t).all()
    delta=np.diff(x,axis=0)
    for j,coef in enumerate(a['coeff']):
        b=j*128
        if b:
            v=slice(max(0,b-1024),b)
            f=a['fast'][v].ravel()
            g=a['down'][v].transpose(1,0,2).reshape(7,-1)
            target=delta[v].ravel()
            # Check all regularized normal equations, including controls.
            residual=f*coef[:,0:1]+g*coef[:,1:2]-target
            close((residual*f).mean(1),-.001*coef[:,0],atol=1e-10)
            close((residual*g).mean(1),-.001*coef[:,1],atol=1e-10)
        else:
            assert not coef.any()
    change=a['pred']-x[:-1,None]
    reader=a['coeff'][ids//128]
    close(change[:,:7],a['fast'][:,None]*reader[:,:,0,None]+a['down']*reader[:,:,1,None],atol=1e-12)
    close(change[2048:,7],a['fast'][2048:]*a['coeff'][16,0,0]+a['down'][2048:,0]*a['coeff'][16,0,1],atol=1e-12)
    assert not change[:,-1].any()
    for j,i in enumerate(PROBE):
        alt=counterfactual(a,i)
        b=starts[i,5]
        same(alt[:starts[i,0]],x[:starts[i,0]])
        same(alt[starts[i,2]:b],x[starts[i,2]:b])
        close(alt[b]-x[b],a['alternate'][i,5]-a['clean'][i,5],atol=1e-12)
        assert not a['odd'][i]
    # Tamper with the very target being scored. Forecast through the cut is invariant.
    cut=starts[PROBE[0],5]
    other=x[:cut+40].copy()
    other[cut:]+=3.125
    alt=predict(other)
    close(alt['pred'][:cut,0],a['pred'][:cut,0],atol=1e-12)
    close(alt['pred'][2048:cut,1],a['pred'][2048:cut,7],atol=1e-12)
    assert (alt['pred'][cut:,0]!=a['pred'][cut:cut+39,0]).any()
    lookup=windows(a)
    assert len(lookup[4])==4 and len(lookup[5])==3 and len(lookup[7])==36
    same(lookup[4],starts[np.arange(2,9,2)*96,5]-1)
    # Reconstruct actual write times from the last earlier use of each queried slot.
    positions=ix[lookup[4]]
    last=[]
    for tick,j in zip(lookup[4],positions):
        if tick not in due:
            last.append(-1)
            continue
        slot=a['slots'][j]
        prev=np.flatnonzero(a['slots'][:j]==slot)
        last.append(t[prev[-1]+1] if a['source'][j]>=0 else -1)
    same(last,score(a)['last_write'])
    assert np.isfinite(a['pred']).all()


def verify(seed):
    for d in WORLDS:
        a=load(seed,d)
        assert a['seed']==seed
        w=generate(seed,d)
        for k,v in {**w,**simulate(w)}.items():
            same(a[k],v)
        check(a,d)


if __name__=='__main__':
    if len(sys.argv)>1:
        verify(int(sys.argv[1]))
    else:
        assert len(list((BASE/'runs').glob('*.npz')))==40
        for d in WORLDS:
            r=json.loads((BASE/'summary.json').read_text())['results'][d]
            assert r==summarize(d) and r['passed']
            assert diagnostic(d)==json.loads((BASE/'diagnostic.json').read_text())[d]
            for j,s in enumerate(SEEDS):
                a=load(s,d)
                for i,t in enumerate(windows(a)):
                    error=np.linalg.norm(a['pred'][t]-a['x'][t+1,None],axis=(0,2))**2
                    ref=np.array(r['rows']['saved'][j][i],float)
                    valid=np.isfinite(ref)
                    close((1-error/error[-1])[valid],ref[valid],atol=1e-10)
        print('Verified 40 lifetimes, registered decisions, return probes and simplifications.')
