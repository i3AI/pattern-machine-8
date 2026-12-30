"""Exploratory communication check using only training cues for factorization."""
import json
import numpy as np
from pm8.unit import bias,features,quant
from pm8.relevance import apply
from run import BASE,TRAIN,BLOCK,SEEDS,world,LOCAL
from score import KEYS,load


def compress(r,q):
    train=bias(features(q[TRAIN-4*BLOCK:TRAIN]))@r['tensor']
    avg=train.mean(0)
    _,s,vt=np.linalg.svd(train-avg,full_matrices=False)
    scale=s[:2]/np.sqrt(len(train))
    basis=vt[:2]
    # Can be precomputed at the sender once per fit.
    matrix=r['tensor'].copy()
    matrix[-1]-=avg
    sent=quant(bias(features(r['cue']))@(matrix@basis.T/scale))
    inferred=avg+(sent*scale)@basis
    return apply(inferred,r['history']),float((s[:2]**2).sum()/(s**2).sum())


def summarize(teacher,d):
    cases=[]
    for seed in SEEDS:
        a=load(seed,teacher,d)
        pred,fraction=compress(a,world(seed)['cue'])
        scores=np.concatenate((a['pred'],pred[:,None]),axis=1)
        mse=((scores-a['target'][:,None])**2).mean(2)
        hold=a['odd']
        split=hold&(a['votes'][:,0]!=a['votes'][:,1])
        total=mse[hold].mean(0)
        cases.append(dict(held=1-total/total[LOCAL],split=mse[split].mean(0),
                          one=mse[hold&~split].mean(0),fraction=fraction))
    diff=np.array([c['held'][-1]-c['held'][0] for c in cases])
    ids=np.random.default_rng(820).integers(20,size=(20000,20))
    return dict(**{k:np.mean([c[k] for c in cases],0).tolist() for k in cases[0]},
                gap=[diff.mean(),*np.quantile(diff[ids].mean(1),[.025,.975])])


if __name__=='__main__':
    result={t+'_'+d:summarize(t,d) for t,d in KEYS}
    for k,x in result.items():
        print(k,'compact Tensor',x['held'][-1],'gain vs weighted',x['gap'],'split MSE',np.round(x['split'],4))
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
