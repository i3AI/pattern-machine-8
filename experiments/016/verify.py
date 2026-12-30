"""Replay all histories. Check packet timing, historical inputs, and frozen scores."""
from importlib import import_module
from itertools import combinations
import json
import sys
import numpy as np
from score import SEEDS,load,summarize,metrics
from run import BASE,DOMAINS,MODELS,END,world,run,train,prev,B,block,PACKET,SAMPLE,P
from pm8.repertoire import errors


def read(u,x,y,t):
    def expand(z):
        i,j=np.triu_indices(z.shape[1])
        return np.column_stack((z,z[:,i]*z[:,j]*np.where(i==j,1.,np.sqrt(2.))))
    def code(z,m):
        v=(expand(z)-m[:,0]) @ m[:,1:]
        return np.rint((v.clip(-3,3)+3)*10.5)/10.5-3
    low=u[:390].reshape(2,65,3)
    zs=[code(np.hstack([a[t-j] for j in range(5)]),m) for a,m in zip(x,low)]
    joint=code(np.hstack(zs),np.column_stack([u[416:430],u[430:458].reshape(14,2)]))
    return unaided(u,y,t)+np.column_stack([joint,np.ones(len(t))]) @ u[458:].reshape(3,2)


def unaided(u,y,t):
    return np.column_stack([*[y[t-j] for j in range(6)],np.ones(len(t))]) @ u[390:416].reshape(13,2)


def independent_gain(loss,keys,stride):
    v=np.stack([loss[k] for k in [-1,*keys]])
    pick=np.argmin(v[:,:-1:stride],axis=0)
    target=v[:,1::stride]
    return 1-target[pick,np.arange(len(pick))].sum()/target[0].sum()


def validate(r,x,y,slot):
    weights={}
    for i in range(END):
        ix=block(i)
        # Draw journal samples directly from their original absolute positions.
        recent=np.arange(max(0,i-16),i)
        starts=(recent[:,None]*B+r['samples'][recent]*PACKET+prev.START).ravel()
        past=(starts[:,None]+np.arange(64)).ravel()
        assert len(past)<=B and (len(past)==0 or past.max()<ix.min())
        ids=[int(k) for k in r['slots'][i,slot] if k>=0]
        def losses(t):
            u=r['routes']
            local=unaided(u[i],y,t)
            loss={-1:errors(local,y[t+1])}
            for k in [*ids,i]:
                loss[k]=errors(read(u[k],x,y,t),y[t+1])
            return loss
        credit=losses(ix)
        if i and slot==1:
            earlier=losses(past)
        keys=[-1,*ids,i]
        scores=np.array([credit[k] for k in keys])
        choose=r['choice'][i,slot].astype(int)
        np.testing.assert_array_equal(np.array(keys)[scores[:,:-1].argmin(0)],choose[1:])
        assert choose[0] in [-1,*ids]
        np.testing.assert_allclose(sum(credit[k][j] for j,k in enumerate(choose)),r['loss'][i,slot])
        gains={}
        rank={}
        for n in (0,1,2):
            for g in combinations([*ids,i],n):
                gains[g]=independent_gain(credit,g,1)
                v=gains[g]
                if slot==0:
                    v+=.5*sum(weights.get(k,0) for k in g)
                elif i:
                    v=.5*(v+independent_gain(earlier,g,2))
                rank[g]=v-.03*len(set(ids)^set(g))
        next_ids=tuple(k for k in r['slots'][i+1,slot] if k>=0)
        assert abs(max(rank.values())-rank[next_ids])<1e-11
        if slot==0:
            weights={k:(7*weights.get(k,0)+max(0,gains[next_ids]-gains[tuple(v for v in next_ids if v!=k)]))/8
                     for k in next_ids}
            np.testing.assert_allclose(r['traces'][i+1,:len(weights)],list(weights.values()),atol=1e-12)


def check(s,d,h):
    r=load(s,d,h)
    new=run(s,d,h)
    assert r.keys()==new.keys()
    for k in new:
        np.testing.assert_array_equal(new[k],r[k])
    x,ys,phase,lags,sample=world(s,d,h)
    assert (phase[22:30]==h).sum()==48 and np.all(phase[31:]==2)
    for slot in (0,1):
        validate(r,x,ys[0],slot)
    ids=set(r['slots'][END].ravel())|{END}
    t=block(END)
    for f,y in enumerate(ys):
        forecasts={k:read(r['routes'][k],x,y,t) for k in ids if k>=0}
        forecasts[-1]=unaided(r['routes'][-1],y,t)
        for j,row in enumerate(r['picked'][f]):
            assert set(row).issubset({-1,END,*r['slots'][END,j]}) if j<5 else (row==(END if j==5 else -1)).all()
            prediction=sum(v*(np.repeat(row,PACKET)==k)[:,None] for k,v in forecasts.items())
            np.testing.assert_allclose(prediction[SAMPLE],r['pred'][f,j],atol=1e-12)
            np.testing.assert_allclose(errors(prediction,y[t+1]),r['future'][f,j],atol=1e-12)
            if j<5:
                for l,k in enumerate(r['slots'][-1,j]):
                    np.testing.assert_allclose(errors(forecasts[k],y[t+1]),r['versions'][f,j,l],atol=1e-12)
    np.testing.assert_array_equal(r['picked'][:,:,0],np.tile(r['picked'][0,:,0],(3,1)))
    np.testing.assert_array_equal(r['pred'][:,:,0],np.tile(r['pred'][0,:,0],(3,1,1)))


def match(s,d):
    w=[world(s,d,h) for h in range(2)]
    r=[load(s,d,h) for h in range(2)]
    np.testing.assert_array_equal(w[0][0],w[1][0])
    for f in range(3):
        a,b=w[0][1][f],w[1][1][f]
        np.testing.assert_array_equal(a[:block(22)[0]+1],b[:block(22)[0]+1])
        np.testing.assert_array_equal(a[block(30)[0]+1:],b[block(30)[0]+1:])
        assert not np.array_equal(a,b)
    for k in ('traces','routes','slots'):
        np.testing.assert_array_equal(r[0][k][:23],r[1][k][:23])
    np.testing.assert_array_equal(r[0]['early'],r[1]['early'])


def cut(d):
    s=SEEDS[0]
    r=load(s,d,0)
    x,ys,_,_,samples=world(s,d,0)
    for i in [10,24,36]:
        y=ys[0].copy()
        a=x.copy()
        ix=block(i)[33*PACKET]
        y[ix+1:]+=2
        a[:,ix:]*=-2
        *_,alt=train(s,a,y,samples,stop=i+1)
        np.testing.assert_array_equal(alt['slots'][:i+1],r['slots'][:i+1])
        np.testing.assert_array_equal(alt['choice'][:i],r['choice'][:i])
        np.testing.assert_array_equal(alt['choice'][i,:,:34],r['choice'][i,:,:34])


if __name__=='__main__':
    if len(sys.argv)>1:
        s=int(sys.argv[1])
        for d in DOMAINS:
            match(s,d)
            for h in [0,1]:
                check(s,d,h)
        print(s,'passed',flush=True)
    else:
        summary=json.loads((BASE/'summary.json').read_text())
        assert len(list((BASE/'runs').glob('*.npz')))==80
        assert list(MODELS)==summary['models']
        for d in DOMAINS:
            assert summary['results'][d]==summarize(d)
            cut(d)
            print(d,'summary and causal cuts passed',flush=True)
