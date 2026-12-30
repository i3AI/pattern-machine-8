"""Replay logs and reconstruct every live, trial and original prediction."""
import json
import numpy as np
from run import BASE,DOMAINS,MODES,RULES,B,LENGTH,SAMPLE,run,world,block
from score import SEEDS,summarize,metrics,load
from pm8.unit import bias,features,quant,ridge
from pm8.message import Message


def read(inputs,p):
    return quant((inputs-p[:,0]) @ p[:,1:])


def check(s,d,m):
    rec=load(s,d,m)
    replay=run(s,d,m)
    assert rec.keys()==replay.keys()
    for k in rec:
        np.testing.assert_array_equal(rec[k],replay[k])
    x,y,onset,_=world(s,d,m)
    assert onset==0 if m=='immediate' else 6*B<=onset<8*B
    np.testing.assert_array_equal(rec['lower'][:,1],rec['lower'][:,3])
    first=np.full(3,-1)
    for i in range(LENGTH):
        t=block(i)
        inputs=[features(np.column_stack([stream[t-j] for j in range(5)])) for stream in x]
        context=bias(np.column_stack([y[t-j] for j in range(6)]))
        target=y[t+1]
        base=context @ rec['base'][i]
        residual=target-base
        ref=np.mean(residual**2)
        np.testing.assert_allclose(ref,rec['ref'][i],atol=1e-12)
        if i<LENGTH-1:
            np.testing.assert_allclose(ridge(context,target),rec['base'][i+1],atol=1e-12)
        for k in range(len(RULES)):
            pair=[read(a,p) for a,p in zip(inputs,rec['lower'][i,k])]
            np.testing.assert_array_equal(np.array(pair)[:,SAMPLE],rec['sent'][i,k])
            joint=features(np.column_stack(pair))
            gains=[]
            for source,loss,key in [('active','mse','pred'),('trial','test_mse','trial_sample'),
                                   ('first','old_mse','original')]:
                packed=rec[source][i,k]
                pred=base if source!='first' else context @ rec['first_base'][i,k]
                if source=='first':
                    np.testing.assert_allclose(((target-pred)**2).mean(),rec['old_ref'][i,k],atol=1e-12)
                if np.any(packed):
                    z=quant((joint-packed[:14]) @ packed[14:42].reshape(14,2))
                    pred=pred+bias(z) @ packed[42:].reshape(3,2)
                err=((target-pred)**2).mean()
                gains.append(1-err/ref)
                np.testing.assert_allclose(err,rec[loss][i,k],atol=1e-12)
                np.testing.assert_allclose(pred[SAMPLE],rec[key][i,k],atol=1e-12)
            if i==LENGTH-1:
                continue
            if k<3:
                locked=k==2 and first[k]>=0
                current=rec['active'][i,k]
                if not locked:
                    if gains[0]<0:
                        current=np.zeros_like(current)
                    if gains[1]>.06 and gains[1]>gains[0]+.03:
                        current=rec['trial'][i,k]
                        if first[k]==-1:
                            first[k]=i
                np.testing.assert_array_equal(rec['active'][i+1,k],current)
                if first[k]>=0:
                    j=first[k]
                    np.testing.assert_array_equal(rec['first'][i+1,k],rec['trial'][j,k])
                    np.testing.assert_array_equal(rec['first_base'][i+1,k],rec['base'][j])
                    if k==2:
                        np.testing.assert_array_equal(rec['lower'][i+1,k],rec['lower'][j,k])
                else:
                    assert not rec['first'][i+1,k].any()
            if k in (0,1):
                anchor=first[k] if k==0 and first[k]>=0 else i
                err=quant(residual/np.sqrt((residual**2).mean(0)))
                for side in range(2):
                    refmap=rec['lower'][anchor,k,side]
                    a=Message()
                    a.first=refmap[:,0],refmap[:,1:]
                    ret=quant(np.column_stack([err[:,u]*pair[1-side][:,v]
                                               for u in range(2) for v in range(2)]))
                    a.update(inputs[side],ret)
                    np.testing.assert_allclose(np.column_stack(a.transform),rec['lower'][i+1,k,side],atol=1e-10)
    return metrics(rec)


def cuts(s,d):
    x,y,o,h=world(s,d,'delayed')
    xp,yp,_,_=world(s,d,'immediate')
    np.testing.assert_array_equal(y,yp)
    np.testing.assert_array_equal(x[0],xp[0])
    np.testing.assert_array_equal(x[1,block(0)[0]+o:],xp[1,block(0)[0]+o:])
    assert (x[1,:o]!=xp[1,:o]).any()
    rec=load(s,d,'delayed')
    for i in [2,12,19,23,30]:
        a,b=x.copy(),y.copy()
        start=block(i)[SAMPLE[7]]+1
        a[:,start:]+=1.25
        b[start:]-=1.75
        alt=run(s,d,'delayed',source=(a,b,0,h[::-1]),stop=i+1)
        # Only the privileged schedule gets the onset. All others remain unchanged.
        for key in ('active','lower','first','trial'):
            np.testing.assert_array_equal(alt[key][:,:5],rec[key][:i+1,:5])
        for key in ('pred','trial_sample','original'):
            np.testing.assert_array_equal(alt[key][-1,:5,:8],rec[key][i,:5,:8])
        assert not np.array_equal(alt['pred'][-1,0,8:],rec['pred'][i,0,8:])


if __name__=='__main__':
    expected=json.loads((BASE/'summary.json').read_text())
    assert len(list((BASE/'runs').glob('*.npz')))==80
    for d in DOMAINS:
        for m in MODES:
            assert expected['results'][d][m]==summarize(d,m)
            results=[check(s,d,m) for s in SEEDS]
            print(d,m,'20 replays, forecasts, alignment and reader identities passed',flush=True)
        cuts(SEEDS[0],d)
        print(d,'causal boundary and identity checks passed',flush=True)
