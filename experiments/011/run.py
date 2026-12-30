"""Two private encoders, one listener, all fits strictly after the observed block."""
from pathlib import Path
import sys
import numpy as np
from pm8.connections import history
from pm8.credit import condition, initial, learn
from pm8.unit import bias, code, features, quant, ridge, taps

BASE = Path(__file__).resolve().parent
DOMAINS = ('symbols','angles')
MODELS = ('conditioned','delayed','direct','self','random','fixed','unaligned','supplied','alone')
B, SHIFT, START = 4096, 512, 6
SAMPLE = np.arange(0,B,128)
TRAIN = slice(SHIFT,-1)


def block(i):
    return START + i*B + np.arange(B)


def circle(a):
    return np.stack([np.cos(a), np.sin(a)],-1)*np.sqrt(2)


def world(seed,domain):
    rng = np.random.default_rng(seed)
    n = START+14*B+1
    lag = rng.integers(1,5,2)
    if domain == 'symbols':
        clean = rng.choice([-1.,1.],(2,n,2))
        factors = np.stack([a*np.roll(a,k,0) for a,k in zip(clean,lag)])
        joint = factors.prod(0)
    else:
        phase = rng.uniform(-np.pi,np.pi,(2,n))
        diff = np.stack([a-np.roll(a,k) for a,k in zip(phase,lag)])
        clean, factors, joint = circle(phase), circle(diff), circle(diff.sum(0))
    # Origins before START are padding. No wraparound samples enter the receiver.
    joint[:max(lag)] = 0
    slow = np.cumprod(np.where(rng.random((n,2))<.01,-1.,1.),0)
    def mix(a):
        return a @ np.linalg.qr(rng.normal(size=(2,2)))[0] + rng.normal(0,.06,a.shape)
    x = np.stack([mix(a) for a in clean])
    y = mix(2.5*slow + np.vstack([np.zeros((1,2)),joint[:-1]]))
    return x,y,factors,lag


def probe(z,target):
    cut = B//2
    w = ridge(bias(z[:cut]),target[:cut])
    return 1-np.mean((bias(z[cut:]) @ w-target[cut:])**2)/np.mean(target[cut:]**2)


def pack(pair):
    return np.stack([np.column_stack((mu,p)) for mu,p in pair])


def emit(x,transform):
    return quant(code(x,transform))


def update(maps,anchor,local,z,teacher,own_next,factors):
    # All z arrays were already transmitted. New transforms enter on the next block.
    new = {}
    for k in maps:
        if k=='random' or (anchor is not None and k=='fixed'):
            new[k] = maps[k]
            continue
        if anchor is None and k in ('fixed','unaligned'):
            new[k] = new['conditioned']
            continue
        pair = []
        for j in range(2):
            if k=='supplied':
                feedback = quant(factors[j,TRAIN])
            elif k=='self':
                feedback = own_next[j,TRAIN]
            elif k=='direct':
                feedback = teacher[TRAIN]
            else:
                neighbor = z[k][1-j]
                mate = neighbor[:-SHIFT-1] if k=='delayed' else neighbor[TRAIN]
                feedback = condition(teacher[TRAIN],mate)
            ref = None if anchor is None or k=='unaligned' else anchor[k][j]
            pair.append(learn(local[j][TRAIN],feedback,ref))
        new[k] = pair
    return new


def run(seed,domain,source=None,stop=13):
    x,y,factors,lag = world(seed,domain) if source is None else source
    rng = np.random.default_rng(seed+100000)
    ix = block(0)
    base = ridge(bias(taps(y,ix)), y[ix+1])
    def alone(t):
        return bias(taps(y,t)) @ base
    rms = np.sqrt(((y[ix+1]-alone(ix))**2).mean(0))
    start = [initial(history(stream,ix),rng) for stream in x]
    maps = {k:start for k in MODELS[:-1]}
    anchor,upper,heads = None,{},{}
    data = {k:[] for k in ('maps','probe','sent','x','factor','y','target','teacher','pred','mse')}
    for i in range(1,stop+1):
        ix = block(i)
        local = [history(stream,ix) for stream in x]
        z = {k:[emit(a,p) for a,p in zip(local,pair)] for k,pair in maps.items()}
        local_pred = alone(ix)
        if i>=6:
            joint = {k:features(np.column_stack(pair)) for k,pair in z.items()}
        if i>=7:
            codes = {k:emit(a,upper[k]) for k,a in joint.items()}
        if i>=8:
            pred = np.stack([local_pred+bias(v) @ heads[k] for k,v in codes.items()] + [local_pred])
            data['pred'].append(pred[:,SAMPLE])
        target = y[ix+1]
        residual = target-local_pred
        teacher = quant(residual/rms)
        data['maps'].append(np.stack([pack(pair) for pair in maps.values()]))
        data['sent'].append(np.stack([[a[SAMPLE] for a in pair] for pair in z.values()]))
        data['probe'].append([[probe(a,factors[j,ix]) for j,a in enumerate(pair)] for pair in z.values()])
        data['x'].append(x[:,ix[SAMPLE]])
        data['factor'].append(factors[:,ix[SAMPLE]])
        data['y'].append(y[ix[SAMPLE]])
        data['target'].append(target[SAMPLE])
        data['teacher'].append(teacher[SAMPLE])
        if i>=8:
            data['mse'].append(((pred-target)**2).mean((1,2)))
        if i==6:
            anchor = maps
            upper = {k:learn(a,teacher) for k,a in joint.items()}
        elif i==7:
            heads = {k:ridge(bias(a),residual) for k,a in codes.items()}
        elif i<13:
            maps = update(maps,anchor,local,z,teacher,x[:,ix+1],factors[:,ix])
    out = {k:np.array(v) for k,v in data.items()}
    out.update(seed=seed,domain=domain,lag=lag,base=base,rms=rms,
               upper=pack(upper.values()),heads=np.stack(list(heads.values())))
    return out


if __name__=='__main__':
    seed = int(sys.argv[1])
    for d in DOMAINS:
        data = run(seed,d)
        np.savez_compressed(BASE/'runs'/f'{seed}_{d}.npz',**data)
        print(seed,d,np.round(1-data['mse'][-1]/data['mse'][-1,-1],3),flush=True)
