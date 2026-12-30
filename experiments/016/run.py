"""Two prior histories. Same present. Three possible futures."""
from importlib import import_module
from pathlib import Path
import sys
import numpy as np
from pm8.repertoire import Repertoire,PACKET,errors
from pm8.consolidation import Consolidation,Journal

prev=import_module('experiments.015.run')
BASE=Path(__file__).resolve().parent
B,START,block,DOMAINS=prev.B,prev.START,prev.block,prev.DOMAINS
END=41
POLICIES=('trace','replay','recent','age','one')
MODELS=POLICIES+('latest','alone')
P=B//PACKET
SAMPLE=np.array([0,31,32,63,96,127,256,512,1024,2048,3072,4095])


def world(seed,d,h):
    rng=np.random.default_rng(seed)
    lags=np.stack([rng.choice(np.arange(1,5),3,replace=False) for _ in range(2)])
    samples=np.stack([rng.choice(P-1,4,replace=False) for _ in range(END)])
    phase=np.zeros((END,8),int)
    phase[10:20]=1
    for i in range(20,31):
        balanced=i in (20,21,30)
        phase[i]=rng.permutation([0,1]*4 if balanced else [0]*6+[1]*2)
        if not balanced and h:
            phase[i]=1-phase[i]
    phase[31:]=2
    n=START+(END+1)*B+1
    shape=(2,n,2)
    clean=rng.choice([-1.,1.],shape) if d=='products' else rng.normal(size=shape)
    slow=np.cumprod(np.where(rng.random((n,2))<.01,-1.,1.),axis=0)
    def observe(a):
        return a @ np.linalg.qr(rng.normal(size=(2,2)))[0]+rng.normal(0,.06,a.shape)
    x=np.stack([observe(a) for a in clean])
    q=np.linalg.qr(rng.normal(size=(2,2)))[0]
    noise=rng.normal(0,.06,(n,2))
    outcomes=[]
    for future in range(3):
        task=np.r_[np.zeros(START,int),phase.ravel().repeat(512),np.full(B+1,future)]
        delayed=[a[np.maximum(0,np.arange(n)-k[task])] for a,k in zip(clean,lags)]
        signal=clean.prod(0)*delayed[0]*delayed[1] if d=='products' else sum(delayed)/np.sqrt(2)
        outcomes.append((2.5*slow+np.vstack([np.zeros((1,2)),signal[:-1]])) @ q+noise)
    return x,outcomes,phase,lags,samples


def policies():
    return [Consolidation('trace'),Consolidation('replay'),Repertoire(2),
            Consolidation('age'),Repertoire(1)]


def forecast(banks,local,ctx,target,live,keep,i):
    pred={-1:ctx @ live.base}
    for k in keep:
        pred[k]=keep[k].predict(local,ctx)[0]
    pred[i],z=live.predict(local,ctx)
    losses={k:errors(v,target) for k,v in pred.items()}
    choices=np.stack([bank.select(losses,i) for bank in banks]+[np.full(P,i),np.full(P,-1)])
    deployed=np.stack([sum(losses[k]*(ids==k) for k in pred) for ids in choices])
    return pred,losses,z,choices,deployed


def train(seed,x,y,samples,stop=END):
    banks=policies()
    journal=Journal()
    live=prev.initial(seed)
    keep={}
    log=[]
    slots=np.full((stop+1,len(banks),2),-1,int)
    traces=np.zeros((stop+1,2))
    selected=[]
    loss=[]
    for i in range(stop):
        log.append(live)
        local,ctx,target=prev.inputs(x,y,i)
        pred,err,z,choices,deployed=forecast(banks,local,ctx,target,live,keep,i)
        selected.append(choices)
        loss.append(deployed.sum(1))
        for j,b in enumerate(banks):
            if isinstance(b,Consolidation) and b.rule=='replay':
                routes={k:keep[k] for k in b.ids}
                routes[i]=live
                b.retain(err,i,journal.evaluate(live,routes))
            else:
                b.retain(err,i)
            slots[i+1,j,:len(b.ids)]=b.ids
        for j,k in enumerate(banks[0].ids):
            traces[i+1,j]=banks[0].trace[k]
        if i<END-1:
            journal.append(x,y,block(i)[samples[i]*PACKET])
        keep={k:live if k==i else keep[k] for b in banks for k in b.ids}
        live=live.refit(local,ctx,z,target)
    return banks,keep,log+[live],dict(slots=slots,traces=traces,
                 choice=np.array(selected,dtype=np.int8),loss=np.array(loss))


def run(seed,d,h):
    x,ys,phase,lags,samples=world(seed,d,h)
    banks,keep,log,rec=train(seed,x,ys[0],samples)
    # Evaluate the exact versions present at the first competition boundary.
    # Missing slots receive zero incremental savings.
    snap=rec['slots'][20]
    early=np.zeros((2,len(POLICIES),2))
    denom=np.zeros(2)
    for i in (20,21):
        local,ctx,target=prev.inputs(x,ys[0],i)
        err={-1:errors(ctx @ log[i].base,target)}
        for k in np.unique(snap):
            if k>=0:
                err[k]=errors(log[k].predict(local,ctx)[0],target)
        for k in (0,1):
            mask=phase[i].repeat(512//PACKET)==k
            denom[k]+=err[-1][mask].sum()
            early[k]+=np.array([err[v][mask].sum() for v in snap.ravel()]).reshape(snap.shape)
    rec['early']=1-early/denom[:,None,None]
    # All three futures use exactly the same parameters and previous decision.
    items=[]
    for y in ys:
        local,ctx,target=prev.inputs(x,y,END)
        pred,err,_,choices,loss=forecast(banks,local,ctx,target,log[-1],keep,END)
        frozen=np.stack([err[v] for v in rec['slots'][-1].ravel()]).reshape(len(banks),2,P)
        measured=np.array([[pred[k][tick] for k,tick in zip(row[SAMPLE//PACKET],SAMPLE)] for row in choices])
        items.append(dict(future=loss,versions=frozen,picked=choices.astype(np.int8),pred=measured,
                     target=target[SAMPLE],reading=y[block(END)[SAMPLE]]))
    rec.update({k:np.stack([a[k] for a in items]) for k in items[0]})
    rec.update(seed=seed,domain=d,history=h,inputs=x[:,block(END)[SAMPLE]],phase=phase,lags=lags,
               samples=samples,routes=np.stack([prev.encode(a) for a in log]))
    return rec


if __name__=='__main__':
    s=int(sys.argv[1])
    for d in DOMAINS:
        for h in (0,1):
            r=run(s,d,h)
            np.savez_compressed(BASE/'runs'/f'{s}_{d}_{h}.npz',**r)
            print(s,d,h,r['slots'][-1,:2].ravel(),flush=True)
