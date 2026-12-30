"""Two local clocks. The final reading alone supplies the ordinary teaching signal."""
import sys
from pathlib import Path
from copy import deepcopy
import numpy as np
from pm8.cascade import Cascade,window,joint_models,WIDTH
from pm8.relevance import apply
from pm8.unit import bias,features,quant

BASE=Path(__file__).resolve().parent
B=1024
CUT=B*16
N=CUT+B
SEEDS=range(82100,82120)
DOMAINS=('pitch','motion')
LAWS=('blend','upper','both')
RULES=('routed','broadcast','misrouted','taught')
METHODS=RULES+('fixed','early','direct','baseline','informed')
BASELINE=7
TEST=np.arange(5,B)


def cues(rng):
    signs=rng.choice([-1,1],(N+5,6))
    signs[:,5]=signs[:,:5].prod(1)
    signs[CUT+5:,5]*=-1
    q=quant(signs@np.linalg.qr(rng.normal(size=(6,6)))[0]+rng.normal(0,.10,size=signs.shape))
    return q,signs,rng.choice(6,2,replace=False)


def rule(signs,pair,signed):
    a=signs[:,0]*signs[:,1]
    b=signs[:,2]*signs[:,3]
    values=np.zeros_like(signs,dtype=float)
    if signed:
        values[:,pair[0]]=(a+b)/2
        values[:,pair[1]]=(a-b)/2
    else:
        values[:,pair[0]]=.5+.25*(a+b)
        values[:,pair[1]]=1-values[:,pair[0]]
    return values


def world(seed,law):
    rng=np.random.default_rng(seed)
    lo,ls,lp=cues(rng)
    hi,hs,hp=cues(rng)
    a=rule(ls,lp,law=='both')
    b=rule(hs,hp,law!='blend')[5:]
    u=np.abs(b[CUT+5:])
    row=(u.cumsum(1)<=rng.random((len(u),1))).sum(1)
    v=np.abs(a[5+CUT+TEST-row])
    col=(v.cumsum(1)<=rng.random((len(v),1))).sum(1)
    alt_row=rng.choice(np.setdiff1d(np.arange(6),hp),size=len(row))
    alt_col=rng.choice(np.setdiff1d(np.arange(6),lp),size=len(row))
    # For the unused-group edit choose a contributing position within that group.
    other=np.abs(a[5+CUT+TEST-alt_row]).argmax(1)
    edits=np.stack((np.column_stack((row,col)),np.column_stack((row,alt_col)),
                    np.column_stack((alt_row,other))))
    streams={}
    for d in DOMAINS:
        if d=='pitch':
            clean=rng.uniform(-np.sqrt(3),np.sqrt(3),(N+5,6,1))
            step=rng.choice([-1.,1.],(len(row),1))
        else:
            phi=rng.uniform(0,2*np.pi,(N+5,6))
            clean=np.sqrt(2)*np.stack((np.cos(phi),np.sin(phi)),axis=-1)
            theta=rng.uniform(0,2*np.pi,len(row))
            step=np.column_stack((np.cos(theta),np.sin(theta)))
        clean[CUT+5:]*=1.5
        obs=clean+rng.normal(0,.04,size=clean.shape)
        hidden=apply(a,clean)
        noise=rng.normal(0,.08,size=hidden[5:].shape)
        y=apply(b,window(hidden))+noise
        streams[d]=dict(x=obs[5:],clean=clean[5:],hidden=hidden[5:],y=y,noise=noise,step=step)
    return dict(lo=lo[5:],hi=hi[5:],ls=ls[5:],hs=hs[5:],lp=lp,hp=hp,a=a[5:],b=b,
                edits=edits,streams=streams)


def learn(lo,hi,x,y,privileged,rule_name):
    model=Cascade()
    track=[]
    for j in range(16):
        t=slice(j*B,(j+1)*B)
        pred,h,a,b=model.predict(lo[t],hi[t],x[t])
        target=model.update(lo[t],hi[t],x[t],h,b,y[t],rule_name,
                            privileged[t] if rule_name=='taught' else None)
        valid=slice(5 if j==0 else 0,None)
        loss=((pred[valid]-y[t][valid])**2).mean()
        track.append((loss,np.stack((model.lower.snapshot(),model.upper.snapshot())),
                      target,quant(h[:,0]),b))
        if j==5 and rule_name=='routed':
            early=deepcopy(model)
    return model,early if rule_name=='routed' else None,tuple(np.stack(v) for v in zip(*track))


def train(w,teacher):
    stream=w['streams'][teacher]
    fitted=[]
    records=[]
    for name in RULES:
        model,old,record=learn(w['lo'],w['hi'],stream['x'],stream['y'],
                               stream['hidden'] if name=='taught' else None,name)
        fitted.append((model.lower,model.upper))
        records.append(record)
        if old is not None:
            early=old
    fitted.extend([(fitted[0][0],early.upper),(early.lower,early.upper)])
    t=slice(CUT-4*B,CUT)
    direct=joint_models(w['lo'][t],w['hi'][t],stream['x'][t],stream['y'][t])
    losses,states,returns,messages,routes=(np.stack(v) for v in zip(*records))
    history=dict(training=losses,states=states,returns=returns.astype('f'),
                 messages=messages.astype('f'),routes=routes.astype('f'))
    return fitted,direct,history


def predict(lows,highs,base,history):
    # One independent six-group window per scored origin. Same cues for all edits.
    out=[]
    for j,(a,b) in enumerate(zip(lows,highs)):
        hidden=np.einsum('ntp,ntpd->ntd',window(a),history)
        if j<6:
            hidden=quant(hidden)
        out.append(apply(b[TEST],hidden))
    out.insert(BASELINE,np.einsum('tp,ntpd->nd',base.reshape(6,6),history))
    return np.stack(out,1)


def evaluate(w,fitted,direct,d):
    stream=w['streams'][d]
    lo,hi=w['lo'][CUT:],w['hi'][CUT:]
    x=stream['x'][CUT:]
    dl,du,base=direct
    lows=np.stack([l.weights(lo) for l,h in fitted]+[bias(features(lo))@dl,w['a'][CUT:]])
    highs=np.stack([h.weights(hi) for l,h in fitted]+[bias(features(hi))@du,w['b'][CUT:]])
    h=window(x)
    pred=predict(lows,highs,base,h)
    changes=[]
    for rows,cols in w['edits'].transpose(0,2,1):
        modified=h.copy()
        modified[np.arange(len(h)),rows,cols]+=stream['step']
        changes.append(predict(lows,highs,base,modified))
    hidden=np.stack([quant(apply(l,x)) for l in lows[:6]])
    return dict(x=x,truth=stream['hidden'][CUT:],target=stream['y'][CUT+5:],step=stream['step'],
                pred=pred,changed=np.stack(changes),hidden=hidden,lows=lows,highs=highs)


def simulate(w,teacher):
    fitted,direct,history=train(w,teacher)
    results=[evaluate(w,fitted,direct,d) for d in DOMAINS]
    shared=('lows','highs')
    record=dict(history,lo=w['lo'][CUT:],hi=w['hi'][CUT:],edits=w['edits'],lp=w['lp'],hp=w['hp'],
                dl=direct[0],du=direct[1],base=direct[2])
    for d,r in zip(DOMAINS,results):
        for k,v in r.items():
            if k in shared:
                if k in record:
                    np.testing.assert_array_equal(record[k],v)
                record[k]=v
            else:
                record[d+'_'+k]=v
    return record


def path(s,law,teacher):
    return BASE/'runs'/f'{s}_{law}_{teacher}.npz'


if __name__=='__main__':
    seed=int(sys.argv[1])
    for law in LAWS:
        w=world(seed,law)
        for t in DOMAINS:
            np.savez_compressed(path(seed,law,t),seed=seed,**simulate(w,t))
