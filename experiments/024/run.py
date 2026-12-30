"""Shadow anticipation on a continuously learning 023 alignment network."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
from pm8.alignment import Alignment
from pm8.cascade import window
from pm8.unit import quant,ridge,features,bias
from pm8.anticipation import Anticipator,teachers,gate,choose,direct,address,HORIZON

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prior023',BASE.parent/'023/run.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
N,B,CUT,SIZE,DOMAINS=prior.N,prior.B,prior.CUT,prior.SIZE,prior.DOMAINS
SEEDS=range(82400,82420)
TESTS=('linked','independent','reversal')
METHODS=('guard','search','expect','instant','direct','guarded direct','compass','guarded compass',
         'old guard','old search','oracle','zero')


def context(seed,phase,test,mode):
    rng=np.random.default_rng([seed,24])
    mapping=rng.permutation(6)
    rng=np.random.default_rng([seed,24,int(test),8])
    n=len(phase)
    base=rng.uniform(0,2*np.pi)
    noise=rng.normal(0,.08,(n+1,2))
    if mode=='independent':
        jumps=rng.random(n)<1/48
        step=rng.integers(1,6,n)*jumps
        step[0]=rng.integers(6)
        phase=step.cumsum()%6
    turns=mapping[phase].copy()
    if mode=='reversal':
        turns[1024:3072]=(turns[1024:3072]+3)%6
    theta=base+(np.r_[0,turns.cumsum()]%6)*np.pi/3
    heading=quant(np.column_stack((np.cos(theta),np.sin(theta)))+noise)
    return np.column_stack((heading[:-1],heading[1:]))


def weights(state,q):
    f=features(q)
    z=quant((f-state[:27])@state[27:81].reshape(27,2))
    return bias(z)@state[81:].reshape(3,6)


def learn(train,test):
    engine=Alignment('base')
    saved={}
    streams=[]
    for learning,src in [(True,train),(False,test)]:
        engine.reset(src['x'].shape[1])
        rows=[]
        for i in range(N if learning else 1):
            t=slice(i*B,(i+1)*B) if learning else slice(None)
            end=src['last'][t,None]-np.arange(6)
            lo,hi=src['lo'][end],src['hi'][t]
            x=src['x'][end[:,:,None]-np.arange(6)]
            low=engine.model.lower.weights(lo.reshape(-1,6)).reshape(len(end),6,6)
            upper=engine.model.upper.weights(hi)
            z=quant(np.einsum('npa,npad->npd',low,x))
            h=window(np.concatenate([engine.candidates,z]))
            prop=np.einsum('na,napd->npd',upper,h)
            r=engine.block(lo,hi,x,src['y'][t],None,learning)
            if learning:
                for k in ('states','gain','ret'):
                    saved.setdefault(k,[]).append(r[k])
            rows.append(dict(z=z,upper=upper,proposal=prop,search=r['phase'],pred=r['pred']))
        v={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        v['old']=weights(saved['states'][11][1],src['hi'])
        v['y']=src['y']
        streams.append(v)
    saved={k:np.stack(v) for k,v in saved.items()}
    saved['ret']=np.rint((saved['ret']+3)*10.5).astype('u1')
    return streams,saved


def fit(obs,base):
    n=len(obs)
    valid=np.arange(n).reshape(N,B)[:,:-16]
    labels=np.stack([teachers(base['proposal'][i*B:(i+1)*B],base['y'][i*B:(i+1)*B]) for i in range(N)])
    states=dict(labels=labels.astype('u1'))
    for name,offset in [('expect',0),('instant',2)]:
        learner=Anticipator()
        history=[]
        for i in range(N):
            rows=slice(max(0,i-3),i+1)
            history.append(learner.fit(obs[valid[rows].ravel(),offset:],labels[rows].ravel()))
        states[name]=np.stack(history)
    for name,geometry in [('direct',False),('compass',True)]:
        x=direct(obs,base['z'],base['upper'],geometry)
        coeff=[]
        for i in range(N):
            t=slice(max(5,(i-3)*B),(i+1)*B)
            coeff.append(ridge(x[t].reshape(-1,x.shape[-1]),base['y'][t].ravel()))
        states[name]=np.stack(coeff)
    return states


def read(obs,base,states,truth,initial=None):
    n=len(obs)
    learning=initial is None
    if learning:
        initial=np.zeros((3,HORIZON))
    z,u,y=base['z'],base['upper'],base['y']
    search=base['search']
    ref=base['pred']
    active=[(slice((i+1)*B,(i+2)*B),i) for i in range(N-1)] if learning else [(slice(None),N-1)]
    def select(name,offset):
        lag=search.copy()
        for t,i in active:
            lag[t]=address(states[name][i],obs[t,offset:])
        return lag
    exp=select('expect',0)
    instant=select('instant',2)
    p=choose(z,u,exp)
    p[:B if learning else 0]=ref[:B if learning else 0]
    use,tail,cost=gate(p,ref,y,initial[0])
    guard=np.where(use,exp,search)
    predictions=[choose(z,u,guard),ref,p,choose(z,u,instant)]
    tails=[tail]
    gates=[use]
    for j,name in enumerate(('direct','compass')):
        x=direct(obs,z,u,j==1)
        pred=ref.copy()
        for t,i in active:
            pred[t]=x[t]@states[name][i]
        take,tail,_=gate(pred,ref,y,initial[j+1])
        tails.append(tail)
        gates.append(take)
        predictions.extend([pred,np.where(take[:,None],pred,ref)])
    for phase in (guard,search):
        old=choose(z,base['old'],phase)
        if learning:
            old[:12*B]=0
        predictions.append(old)
    predictions.extend([choose(z,u,truth),np.zeros_like(ref)])
    return dict(pred=np.stack(predictions,1).astype('f'),phase=np.column_stack((guard,search,exp,instant)).astype('u1'),
                gates=np.stack(gates,1),cost=cost,tail=np.stack(tails),obs=obs.astype('f'))


def records(seed,d):
    train,test=prior.world(seed,d)
    (a,b),data=learn(train,test)
    obs=context(seed,train['phase'],False,'linked')
    states=fit(obs,a)
    data.update(states)
    outcome=read(obs,a,states,train['phase'])
    for key,v in outcome.items():
        data['train_'+key]=v
    tests=[read(context(seed,test['phase'],True,mode),b,states,test['phase'],outcome['tail']) for mode in TESTS]
    for key in tests[0]:
        data['test_'+key]=np.stack([case[key] for case in tests])
    for key,s in [('train_',train),('test_',test)]:
        data[key+'target']=s['y']
        data[key+'truth']=s['phase'].astype('u1')
        data[key+'age']=np.abs(s['b']).argmax(1).astype('u1')
    return data


def path(seed,d):
    return BASE/'runs'/f'{seed}_{d}.npz'


if __name__=='__main__':
    seed=int(sys.argv[1])
    for d in DOMAINS:
        np.savez_compressed(path(seed,d),seed=seed,**records(seed,d))
