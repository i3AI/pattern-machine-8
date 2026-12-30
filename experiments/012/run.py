"""One slower clock. All error feedback from real outcomes arrives after prediction."""
from importlib import import_module
from pathlib import Path
import sys
import numpy as np
from pm8.connections import history
from pm8.credit import condition, learn
from pm8.expectation import cycle_history, anticipate, mixture, revise
from pm8.unit import bias, code, features, quant, ridge, taps

prev = import_module('experiments.011.run')
BASE = Path(__file__).resolve().parent
DOMAINS, B, START, block = prev.DOMAINS, prev.B, prev.START, prev.block
CLOCK = 8
MODELS = ('feedback','linear','raw','bottom','prior','stale','delayed','direct','slow','alone','inverted')
GROUPS = ('all','weak','clear','clear_reverse','weak_reverse')


def span(a,b):
    return np.arange(START+a*B,START+b*B)


def world(seed,d,*,probe_rng=None):
    rng = np.random.default_rng(seed)
    n = START+17*B+1
    lag = rng.integers(1,5,2)
    delay = int(rng.integers(2,6)*CLOCK)
    event = rng.choice([1,-1,0],n,p=[.8,.1,.1])
    event[:delay] = 0
    signs = d=='symbols'
    def uniform():
        return rng.choice([-1.,1.],(n,2)) if signs else rng.uniform(-np.pi,np.pi,n)
    joint = uniform()
    for i in range(delay,n):
        if event[i]:
            before = joint[i-delay]
            joint[i] = before*event[i] if signs else before+np.pi*(event[i]<0)
    first = uniform()
    second = joint*first if signs else joint-first
    states = []
    for f,h in zip((first,second),lag):
        x = uniform()
        for k in range(h):
            seq = f[h+k::h]
            x[h+k::h] = x[k]*np.cumprod(seq,0) if signs else x[k]+np.cumsum(seq)
        states.append(x)
    to_vec = (lambda a:a) if signs else prev.circle
    clean = to_vec(np.stack(states))
    factors = to_vec(np.stack([first,second]))
    if probe_rng is not None:
        unfaded = clean[1].copy()
    faded = rng.random(n)<.22
    faded[:block(8)[0]] = False
    clean[1,faded] *= .1
    slow = np.cumprod(np.where(rng.random((n,2))<.01,-1.,1.),0)
    rotations = []
    def mix(a):
        rotations.append(np.linalg.qr(rng.normal(size=(2,2)))[0])
        return a @ rotations[-1] + rng.normal(0,.06,a.shape)
    sensors = np.stack([mix(a) for a in clean])
    def delayed(v):
        return np.vstack([np.zeros((1,2)),v[:-1]])
    y = mix(2.5*slow+delayed(to_vec(joint)))
    other = mix(delayed(factors[1]))
    record = dict(x=sensors,y=y,factor=factors,lag=lag,delay=delay,event=event,faded=faded,other=other)
    if probe_rng is not None:
        # Experiment 013. Use separate sensor noise without consuming any world draws.
        record['probe'] = unfaded @ rotations[1] + probe_rng.normal(0,.06,unfaded.shape)
    return record


def unpack(a):
    return a[:,0],a[:,1:]


def bottom(seed,d,w):
    original = prev.run(seed,d,(w['x'],w['y'],w['factor'],w['lag']),stop=7)
    m=original['maps'][-1,0]
    u=original['upper'][0]
    t=span(7,17)
    a,b=[quant(code(history(stream,t),unpack(p))) for stream,p in zip(w['x'],m)]
    joint=quant(code(features(np.column_stack((a,b))),unpack(u)))
    saved=dict(lower=m,upper=u,head=original['heads'][0],base=original['base'],rms=original['rms'])
    return saved,a,b,joint


def forecast(seed,d,w):
    p,a,b,joint=bottom(seed,d,w)
    y=w['y']
    t=span(7,17)
    base=bias(taps(y,t)) @ p['base']
    raw=bias(joint) @ p['head']
    residual=y[t+1]-base
    err=quant(residual/p['rms'])
    received=condition(err,a)
    first=slice(0,B)
    p['return_map']=ridge(bias(received[first]),b[first])
    p['other_head']=ridge(bias(b[first]),w['other'][t[first]+1])
    teach=bias(received) @ p['return_map']
    h=cycle_history(joint,np.arange(B,len(t)),CLOCK)
    projection=learn(h[:2*B],err[B:3*B])
    p['projection']=np.column_stack(projection)
    p['readout']=ridge(bias(quant(code(h[2*B:3*B],projection))),err[3*B:4*B])
    slow=np.zeros_like(err)
    # Reserve 64 live forecasts at the start of block 11 for the delayed control.
    slow[4*B:]=anticipate(h[3*B:],projection,p['readout'])
    learn_ix=np.arange(4*B+64,6*B)
    test=np.arange(6*B,10*B)
    z=b[learn_ix]
    context=condition(slow[learn_ix],a[learn_ix])
    old=condition(slow[learn_ix-64],a[learn_ix])
    for name,design in [('feedback',mixture(z,context)),('linear',mixture(z,context,energy=False)),
                        ('bottom',mixture(z)),('prior',mixture(context)),('delayed',mixture(z,old))]:
        p[name]=ridge(design,teach[learn_ix])
    p['direct']=ridge(mixture(raw[learn_ix],slow[learn_ix]*p['rms']),residual[learn_ix])
    p['slow']=ridge(bias(slow[learn_ix]),residual[learn_ix])
    a,b,now,stale,base,raw=(a[test],b[test],slow[test],slow[test-64],base[test],raw[test])
    codes = dict(feedback=revise(b,now,a,p['feedback']),
                 linear=revise(b,now,a,p['linear'],energy=False),raw=b,
                 bottom=quant(mixture(b) @ p['bottom']),
                 prior=quant(mixture(condition(now,a)) @ p['prior']),
                 stale=revise(b,stale,a,p['feedback']),
                 delayed=revise(b,stale,a,p['delayed']),
                 direct=b,slow=b,alone=b,inverted=revise(b,-now,a,p['feedback']))
    pred=[]
    for k,v in codes.items():
        upper=quant(code(features(np.column_stack((a,v))),unpack(p['upper'])))
        main=base+bias(upper) @ p['head']
        other=bias(v) @ p['other_head']
        if k=='direct':
            main=base+mixture(raw,now*p['rms']) @ p['direct']
        if k=='slow':
            main=base+bias(now) @ p['slow']
        if k=='alone':
            main,other=base,np.zeros_like(other)
        pred.append([main,other])
    assert tuple(codes)==MODELS
    p.update(seed=seed,domain=d)
    return p,np.array(pred),np.stack(list(codes.values())),a,now,joint[test]


def masks(w,t):
    weak=w['faded'][t]|w['faded'][t-w['lag'][1]]
    reverse=w['event'][t]==-1
    return np.stack([np.ones_like(weak),weak,~weak,~weak&reverse,weak&reverse])


def digits(v):
    return np.rint((v+3)*10.5).astype(np.uint8)


def run(seed,d):
    w=world(seed,d)
    p,pred,codes,a,now,joint=forecast(seed,d,w)
    t=span(13,17)
    target=np.stack([w[k][t+1] for k in ('y','other')])
    conditions=masks(w,t)
    loss=((pred-target)**2).mean(-1)
    ix=np.stack([np.flatnonzero(g)[np.linspace(0,g.sum()-1,24,dtype=int)] for g in conditions])
    p.update(lag=w['lag'],delay=w['delay'],categories=conditions,counts=conditions.sum(1),
             mse=np.stack([loss[:,:,g].mean(2) for g in conditions]),
             a=digits(a),codes=digits(codes),now=digits(now),joint=digits(joint),
             sample=ix,target=target[:,ix],pred=pred[:,:,ix],obs=w['y'][t[ix]],
             sensors=w['x'][:,t[ix]],events=w['event'][t],attenuated=w['faded'][t])
    return p


if __name__=='__main__':
    s=int(sys.argv[1])
    for d in DOMAINS:
        r=run(s,d)
        np.savez_compressed(BASE/'runs'/f'{s}_{d}.npz',**r)
        print(s,d,np.round(1-r['mse'][0,:5]/r['mse'][0,9],2).T,flush=True)
