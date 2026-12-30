"""An attached consumer with its own sparse factual evidence."""
import numpy as np
from pm8.contact import fit
from pm8.transfer import step

def normalize(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.where(n>0,n,1)

def messages(q,upper,projection):
    # Source uses 32 blocks before attachment. No new response enters these maps.
    live=(q.reshape(-1,64,36)@upper[0,32:]).reshape(-1,8)
    private=(q.reshape(-1,64,36)@upper[1,32:]).reshape(-1,8)
    return normalize(np.stack([live,q@upper[0,32],private,q@projection]))

def attach(msg,q,group,opts,pay,feedback,F):
    # Independent fits, batched only for equal input sizes.
    sources=(msg,np.stack([q,q]),np.empty((1,len(q),0)),np.eye(F)[group][None])
    inputs=[np.concatenate((np.ones((*a.shape[:2],1)),a),2) for a in sources]
    grams=[np.zeros((len(x),4*x.shape[2]+1,4*x.shape[2]+1)) for x in inputs]
    coeff=[];outputs=[]
    for t in range(0,len(q),64):
        h=slice(t,t+64);ix=np.flatnonzero(feedback[h])
        w=[fit(g).reshape(len(x),-1,4) for g,x in zip(grams,inputs)]
        coeff.append(np.concatenate([v.ravel() for v in w]))
        if t==1536:fixed=w[0][0].copy()
        signal=np.concatenate([x[:,h]@v for x,v in zip(inputs,w)])
        old=inputs[0][0,h]@fixed if t>=1536 else np.zeros((64,4))
        signal=np.concatenate([signal,old[None]])
        scores=(signal[:,:,None]*opts[h]).sum(3)
        choice=scores.argmax(2);reward=pay[h][np.arange(64),choice]
        outputs.append((choice.T,scores.max(2).T,reward.T))
        facts=choice[:8,ix].copy();facts[5]=facts[0]
        actions=opts[h][ix,facts];obs=pay[h][ix,facts]
        for i,(x,j) in enumerate(zip(inputs,[slice(4),slice(4,6),slice(6,7),slice(7,8)])):
            teach=(x[:,h][:,ix,:,None]*actions[j,:,None,:]).reshape(len(x),len(ix),-1)
            grams[i]=step(grams[i],teach,obs[j],.98)
    j,p,y=map(np.concatenate,zip(*outputs))
    return dict(coeff=np.stack(coeff),choice=j.astype('b'),prediction=p,reward=y)
