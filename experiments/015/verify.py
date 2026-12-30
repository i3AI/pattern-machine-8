"""Audit the logged decisions and replay ties with reversed enumeration."""
from itertools import combinations
import json
import sys
import numpy as np
from run import (BASE, B, MODELS, PACKET, PACKETS, DOMAINS, encode, inputs, run, stream, world)
from score import SEEDS, summarize
from audit import audit,load,predict


def enumerate_sets(bank,k,errors,capacity,reverse):
    # Keep the current set first on a tie. Otherwise enumerate replacements
    # in forward or reverse order, without changing any scores.
    choices=[tuple(sorted(p)) for i in range(min(len(bank)+1,capacity)+1)
             for p in combinations((*bank,k),i)]
    if reverse:
        choices.reverse()
    scores={}
    for group in choices:
        keys=(-1,*group)
        table=np.stack([errors[j] for j in keys])
        take=table[:,:-1].argmin(0)
        total=sum(table[z,1:][take==z].sum() for z in range(len(keys)))
        scores[group]=1-total/table[0,1:].sum()-.03*len(set(group)^set(bank))
    return max(choices,key=lambda g:(scores[g],g==bank))


def replay(a,x,y,reverse):
    ids=[(),(),()]
    head=[-1]*3
    return_loss=0.
    first_return=a['changes'][1]
    for i in range(32):
        local,ctx,target=inputs(x,y,i)
        base=ctx @ a['routes'][i,390:416].reshape(13,2)
        options={k:predict(a['routes'][k],local,ctx) for k in {i,*ids[0],*ids[1]}}
        options[-1]=base
        loss={k:((v-target)**2).mean(1) for k,v in options.items()}
        # Match the registered two-coordinate reduction exactly, including ties.
        err={k:((v-target)**2).reshape(-1,PACKET,2).mean((1,2)) for k,v in options.items()}
        for j in range(3):
            bank=ids[j]
            if not reverse:
                np.testing.assert_array_equal([k for k in a['stored'][i,j] if k>=0],bank)
            possible=(-1,*bank,i)
            v=np.stack([err[z] for z in possible])
            selected=np.r_[head[j],np.array(possible)[v[:,:-1].argmin(0)]]
            if not reverse:
                np.testing.assert_array_equal(selected,a['selected'][i,j])
                assert set(selected).issubset(set(possible))
                expected=np.array([err[z][u]*PACKET for u,z in enumerate(selected)])
                np.testing.assert_allclose(expected,a['packet_loss'][j,i*PACKETS:(i+1)*PACKETS],atol=1e-11)
            if j==0 and (i+1)*B>first_return:
                pick=np.repeat(selected,PACKET)
                used=sum((pick==z)*loss[z] for z in possible)
                return_loss+=used[max(0,first_return-i*B):].sum()
            if i<31:
                ids[j]=enumerate_sets(bank,i,err,2-j,reverse)
                head[j]=min((-1,*ids[j]),key=lambda k:err[k][-1])
    return 1-return_loss/a['return_loss'][-1]


def check(s,d):
    rec=load(s,d)
    new=run(s,d)
    assert rec.keys()==new.keys()
    for k in new:
        np.testing.assert_array_equal(new[k],rec[k])
    result=audit(s,d)
    with np.load(BASE/'checks'/f'{s}_{d}.npz') as a:
        for k in result:
            np.testing.assert_array_equal(result[k],a[k])
    x,y,lag,changes,task=world(s,d)
    assert (lag[:,0]!=lag[:,1]).all()
    assert np.array_equal(np.flatnonzero(task[1:]!=task[:-1])+1,changes)
    assert np.all(np.diff(changes)>=512)
    expected=1-rec['return_loss'][0]/rec['return_loss'][-1]
    measured=replay(rec,x,y,False)
    np.testing.assert_allclose(measured,expected,atol=1e-12)
    reverse=replay(rec,x,y,True)
    return dict(registered=float(expected),reversed=float(reverse),tie=bool(result['removal']>=0
                and result['advantage']==0))


def cut(d):
    s=SEEDS[0]
    rec=load(s,d)
    x,y,_,changes,_=world(s,d)
    for pos in [int(changes[0]),int(changes[1]),int(changes[4])]:
        i,h=divmod(pos,B)
        tx,ty=x.copy(),y.copy()
        # Alter all outcomes in and after the packet containing the switch.
        loc=6+i*B+(h//PACKET)*PACKET
        tx[:,loc:]*=-2
        ty[loc+1:]+=4
        log,stored,choices=stream(s,tx,ty,stop=i+1)
        np.testing.assert_array_equal(stored,rec['stored'][:i+1])
        np.testing.assert_array_equal(np.stack(list(map(encode,log))),rec['routes'][:i+1])
        np.testing.assert_array_equal(choices[:i],rec['selected'][:i])
        np.testing.assert_array_equal(choices[i,:,:h//PACKET+1],rec['selected'][i,:,:h//PACKET+1])


if __name__=='__main__':
    saved=json.loads((BASE/'summary.json').read_text())
    assert saved['models']==list(MODELS)
    assert len(list((BASE/'runs').glob('*.npz')))==40
    if len(sys.argv)>1:
        s=int(sys.argv[1])
        for d in DOMAINS:
            (BASE/'checks'/f'{s}_{d}.json').write_text(json.dumps(check(s,d),indent=2)+'\n')
    else:
        for d in DOMAINS:
            assert summarize(d)==saved['results'][d]
            cut(d)
            rows=[json.loads((BASE/'checks'/f'{s}_{d}.json').read_text()) for s in SEEDS]
            print(d,sum(r['tie'] for r in rows),'exact eviction ties',
                  {k:np.mean([r[k] for r in rows]) for k in ('registered','reversed')},
                  'checks passed',flush=True)
