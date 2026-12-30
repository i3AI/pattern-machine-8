"""Independent forecast reconstruction and information boundary checks."""
import json
import numpy as np
from run import (BASE,DOMAINS,MODELS,GROUPS,CLOCK,span,world,run,forecast,
                 prev,unpack,digits,B)
from pm8.unit import bias,features,quant,code,ridge
from score import SEEDS,load,summarize


def check(seed,d):
    r=load(seed,d)
    replay=run(seed,d)
    assert r.keys()==replay.keys()
    for k,v in replay.items():
        np.testing.assert_array_equal(v,r[k])
    w=world(seed,d)
    t=span(13,17)
    # Check all 2,048 forecasts per cycle position against saved weights,
    # explicitly using just the history available before that cycle starts.
    y=w['y']
    base=bias(np.hstack([y[t-i] for i in range(6)])) @ r['base']
    ix=np.arange(t[0]-5*CLOCK,t[-1]+1)
    a,b=[quant(code(features(np.hstack([stream[ix-j] for j in range(5)])),unpack(m)))
         for stream,m in zip(w['x'],r['lower'])]
    def up(a,b):
        return quant(code(features(np.hstack([a,b])),unpack(r['upper'])))
    current=up(a,b)
    steps=current.reshape(-1,8,2)
    past=np.stack([steps[j-5:j][::-1] for j in range(5,len(steps))])
    h=features(past.transpose(0,2,1,3).reshape(len(t),10))
    now=quant(bias(quant(code(h,unpack(r['projection'])))) @ r['readout'])
    a,b=a[40:],b[40:]
    np.testing.assert_array_equal(digits(now),r['now'])
    np.testing.assert_array_equal(digits(a),r['a'])
    np.testing.assert_array_equal(digits(b),r['codes'][2])
    np.testing.assert_array_equal(digits(current[40:]),r['joint'])
    def fuse(x,y):
        q=np.hstack([x,y])
        return bias(np.hstack([q,q*np.mean(x*x,1)[:,None],q*np.mean(y*y,1)[:,None]]))
    context=quant(np.column_stack([now[:,i]*a[:,j] for i in range(2) for j in range(2)]))
    refined=quant(fuse(b,context) @ r['feedback'])
    np.testing.assert_array_equal(digits(refined),r['codes'][0])
    weak=w['faded'][t] | w['faded'][t-w['lag'][1]]
    rev=w['event'][t]<0
    groups=[np.ones(len(t),bool),weak,~weak,~weak&rev,weak&rev]
    np.testing.assert_array_equal(groups,r['categories'])
    assert (r['counts']>0).all()
    joint=bias(current[40:]) @ r['head']
    truth=np.stack([y[t+1],w['other'][t+1]])
    np.testing.assert_array_equal(truth[:,r['sample']],r['target'])
    for k,name in enumerate(MODELS):
        z=r['codes'][k].astype(float)/10.5-3
        main=base+bias(up(a,z)) @ r['head']
        other=bias(z) @ r['other_head']
        if name=='direct':
            main=base+fuse(joint,now*r['rms']) @ r['direct']
        elif name=='slow':
            main=base+bias(now) @ r['slow']
        elif name=='alone':
            main,other=base,np.zeros_like(base)
        pred=np.stack([main,other])
        np.testing.assert_allclose(pred[:,r['sample']],r['pred'][k],atol=1e-12)
        loss=((truth-pred)**2).mean(2)
        for j,g in enumerate(groups):
            np.testing.assert_allclose(loss[:,g].mean(1),r['mse'][j,k],atol=1e-12)
    # Exploratory diagnostic only. Can a new reader recover each private factor?
    def decode(z,f,g):
        train=g & (t<t[len(t)//2])
        test=g & ~train
        w=ridge(bias(z[train]),f[train])
        return 1-((bias(z[test])@w-f[test])**2).mean()
    return [decode(z,w['factor'][j,t],~weak) for j,z in enumerate([a,b])]


def cut(seed,d):
    w=world(seed,d)
    p,pred,codes,a,now,joint=forecast(seed,d,w)
    inherited=prev.run(seed,d,(w['x'],w['y'],w['factor'],w['lag']),stop=7)
    for k,m in [('lower',inherited['maps'][-1,0]),('upper',inherited['upper'][0]),
                ('head',inherited['heads'][0]),('base',inherited['base'])]:
        np.testing.assert_array_equal(p[k],m)
    fake=dict(w,factor=-w['factor'],lag=w['lag'][::-1],event=-w['event'],faded=~w['faded'],
              other=np.roll(w['other'],31,axis=0))
    _,p2,z2,_,_,_=forecast(seed,d,fake)
    np.testing.assert_array_equal(p2[:,0],pred[:,0])
    np.testing.assert_array_equal(z2,codes)
    assert not np.array_equal(p2[0,1],pred[0,1])
    for j in (0,321,2047):
        start=span(13,17)[8*j]
        fake=dict(w,x=w['x'].copy(),y=w['y'].copy())
        fake['x'][:,start:]+=1
        fake['y'][start:]-=1
        _,p2,z2,_,n2,_=forecast(seed,d,fake)
        np.testing.assert_array_equal(n2[:8*j+8],now[:8*j+8])
        np.testing.assert_array_equal(p2[:,:,:8*j],pred[:,:,:8*j])
        assert not np.array_equal(p2[:,:,8*j],pred[:,:,8*j])
    # Next observations and labels must never influence the current prediction.
    offset=9971
    start=span(13,17)[offset]
    fake=dict(w,x=w['x'].copy(),y=w['y'].copy())
    fake['x'][:,start+1:]+=1
    fake['y'][start+1:]-=1
    p2=forecast(seed,d,fake)[1]
    np.testing.assert_array_equal(p2[:,:,:offset+1],pred[:,:,:offset+1])


if __name__=='__main__':
    expected=json.loads((BASE/'summary.json').read_text())
    assert expected['models']==list(MODELS) and expected['groups']==list(GROUPS)
    assert len(list((BASE/'runs').glob('*.npz')))==40
    diagnostics={}
    for d in DOMAINS:
        assert expected['results'][d]==summarize(d)
        values=np.array([check(s,d) for s in SEEDS])
        cut(SEEDS[0],d)
        diagnostics[d]=values.tolist()
        print(d,'20 replays, causal and consumer checks passed. Exploratory factor recovery minima',
              values.min(0),'seeds',np.array(SEEDS)[values.argmin(0)],flush=True)
    (BASE/'diagnostic.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
