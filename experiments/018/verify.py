"""Independently audit matched causes, interval evidence, decisions and readouts."""
import json,sys
import numpy as np
from run import BASE,CUT,SEEDS,DOMAINS,world,simulate,fit,test,encode
from score import summarize,load
from diagnose import summary


def verify(seed,d):
    r=load(seed,d)
    for k,v in simulate(seed,d).items():
        np.testing.assert_array_equal(v,r[k])
        assert np.isfinite(v).all()
    w=world(seed,d)
    z,p=encode(w['x'])
    at=r['at']
    assert (at==np.flatnonzero(p[CUT:])+CUT).all()
    for key in ('b','signals','y'):
        for j in (1,2):
            np.testing.assert_array_equal(w[key][0,:CUT],w[key][j,:CUT])
    # Recreate the clean branches by inserting an actual extra event.
    start=w['start']
    visible=w['state'][start]
    for l,m,f,g,h in r['probes']:
        q=np.searchsorted(start,l)
        assert q>=np.searchsorted(start,CUT)+8 and h<=len(w['x'])
        assert (start[q:q+4]==[l,f,g,h]).all() and 2<=m-l<=f-l-3
        old=visible[q-3:q+3]
        new=np.insert(old,4,old[3],axis=0)
        def values(a):
            if d=='signs':
                return a[2:-1]*a[:-3]
            return (a[2:-1]+a[:-3])/np.sqrt(2)
        repeat=np.repeat(values(new),np.diff([l,m,f,g,h]),axis=0)
        plain=np.repeat(values(old),np.diff([l,f,g,h]),axis=0)
        brief=plain.copy()
        brief[m-l]=repeat[m-l]
        persistent=plain.copy()
        persistent[:f-l]=repeat[:f-l]
        np.testing.assert_allclose(w['signals'][:,l:h],np.stack([repeat,brief,persistent]))
        for key in ('b','y'):
            np.testing.assert_array_equal(w[key][0,l:f],w[key][2,l:f])
            np.testing.assert_array_equal(w[key][0,l:m+1],w[key][1,l:m+1])
        where=np.searchsorted(at,[f,g])
        assert (at[where]==[f,g]).all()
        np.testing.assert_array_equal(r['scored'][:,np.searchsorted(r['probes'][:,0],l)],r['pred'][:,where])
        for key in ('down','age','evidence'):
            np.testing.assert_array_equal(r[key][0,where[0]],r[key][2,where[0]])
    if d=='signs':
        left,mid,first=r['probes'][:,:3].T
        hidden=(w['signals'][0,left]==w['signals'][0,mid]).all(1)
        np.testing.assert_array_equal(hidden,r['age'][0,np.searchsorted(at,first)]==0)
    origins=np.flatnonzero(p)
    offset=len(origins)-len(at)
    # Index absolute time rather than the fitted model's vectorized gathers.
    for branch in range(3):
        y=w['y'][branch]
        b=w['b'][branch]
        observed=[]
        for back in (1,2):
            i=np.arange(offset,len(origins))-back
            first,stop=origins[i],origins[i+1]
            obs=y[np.column_stack((first,np.maximum(first,stop-2),stop-1))]
            observed.append(np.rint((np.clip(obs,-3,3)+3)*10.5)/10.5-3)
        ev=np.stack(observed,1)
        np.testing.assert_array_equal(ev,r['evidence'][branch])
        flags=(np.linalg.norm(ev[:,:,1:]-ev[:,:,:1],axis=3)>1).all(2)
        age=np.select([flags[:,0],flags[:,1]],[1,2],0)
        np.testing.assert_array_equal(age,r['age'][branch])
        older=np.flatnonzero(age==2)
        assert (older>0).all()
        prev=r['down'][branch,older-1]
        err=((prev[:,[1,2]]-ev[older,0,0,None])**2).sum(2)
        np.testing.assert_array_equal(r['chosen'][branch,older],err[:,1]<err[:,0])
        assert not r['chosen'][branch,age!=2].any()
        down=r['down'][branch]
        expected=np.where((age==1)[:,None],down[:,3],np.where(r['chosen'][branch,:,None],down[:,2],down[:,1]))
        np.testing.assert_array_equal(expected,down[:,0])
        local=np.column_stack([b[at-k] for k in range(6)]+[y[at-k] for k in range(1,7)])
        for j in range(7):
            features=np.column_stack((local,down[:,j if j<5 else 0])) if j!=5 else local
            weights=r['heads'][j if j<5 else 1] if j!=5 else r['local']
            pred=features@weights[:-1]+weights[-1]
            np.testing.assert_allclose(pred,r['pred'][branch,:,j],atol=1e-12)
    # A changed current outcome and arbitrary future evidence must not affect this forecast.
    model,weights=fit(z,p,w['b'][0],w['y'][0])
    i=len(at)//2
    t=at[i]
    b,y=w['b'][0].copy(),w['y'][0].copy()
    b[t+1:]+=5
    y[t:]-=3
    z[t+1:]*=-1
    other=test(z,p,b,y,model,weights)
    np.testing.assert_array_equal(other['pred'][:i+1],r['pred'][0,:i+1])
    assert (other['pred'][i+1:]!=r['pred'][0,i+1:]).any()


if __name__=='__main__':
    if len(sys.argv)>1:
        for d in DOMAINS:
            verify(int(sys.argv[1]),d)
    else:
        assert len(list((BASE/'runs').glob('*.npz')))==40
        report=json.loads((BASE/'summary.json').read_text())['results']
        for d in DOMAINS:
            a=report[d]
            assert json.loads(json.dumps(summarize(d)))==a
            assert summary(d)==json.loads((BASE/'diagnostic.json').read_text())[d]
            assert [k for k,v in a['gates'].items() if not v]==['sustained']
            for i,s in enumerate(SEEDS):
                r=load(s,d)
                err=r['scored']-r['y'][:,r['probes'][:,2:4]-CUT,None]
                total=np.linalg.norm(err.reshape(3,-1,7,2),axis=(1,3))**2
                np.testing.assert_allclose((1-total/total[:,5:6]).mean(0),a['per_seed'][i],atol=1e-10)
        print('40 archives, paired forecasts, summary and diagnostic verified')
