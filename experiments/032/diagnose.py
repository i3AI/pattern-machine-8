"""Separate lag in the weights from lag in choosing an address."""
import json
import numpy as np
from run import BASE,SEEDS,WORLDS,B,load

def first(x):
    hit=np.flatnonzero(x[:-2]&x[1:-1]&x[2:])
    return int(hit[0])*128 if len(hit) else None


def replay(records,offset):
    n=len(records)
    rows=np.arange(n)
    def get(k):return np.stack([a[k][offset:offset+2048] for a in records])
    train=get('samples').astype(float)*.3
    target=get('target').astype(float)*.3
    schedule=get('schedule')
    prediction=get('pred')
    known=get('known')
    chosen=get('choice')[:,:,0]
    prior=np.array([a['known'][offset-1] for a in records])
    bank=np.stack([a['state'][offset//1024,:72] for a in records]).reshape(n,2,4,3,3)
    output=np.empty((n,2048,3,3))
    mul=lambda w,x:np.einsum('...ij,...j->...i',w,x).clip(-2.1,2.1)
    for t in range(2048):
        i,k,_=schedule[:,t].T
        x,b=train[:,t].transpose(1,0,2)
        h=mul(bank[rows,i],x[:,None])
        route=mul(bank[rows,1-i].swapaxes(-2,-1),np.rint(h/.3).clip(-7,7)*.3)
        output[:,t,0]=np.where((chosen[:,t]>=0)[:,None],route[rows,chosen[:,t]],0.)
        output[:,t,1]=route[rows,prior]
        output[:,t,2]=route[rows,known[:,t]]
        w=bank[rows,i,k]
        f=b-mul(w,x)
        g=x-mul(w.swapaxes(1,2),b)
        delta=f[:,:,None]*x[:,None,:]/(1+(x*x).sum(1))[:,None,None]
        delta+=b[:,:,None]*g[:,None,:]/(1+(b*b).sum(1))[:,None,None]
        bank[rows,i,k]=(w+.08*delta).clip(-2,2)
        if (t+1)%1024==0:
            saved=np.stack([a['state'][(offset+t+1)//1024,:72] for a in records])
            np.testing.assert_allclose(bank.reshape(n,-1),saved,atol=1e-10)
    np.testing.assert_allclose(output[:,:,[0,2]],prediction[:,:,[0,9]],atol=1e-7)
    p=output.reshape(n,16,128,3,3)
    y=target.reshape(n,16,128,1,3)
    power=(y*y).sum((2,4))
    savings=1-((p-y)**2).sum((2,4))/power
    alignment=(p*y).sum((2,4))/np.sqrt(power*np.maximum((p*p).sum((2,4)),1e-14))
    use=(chosen==known).reshape(n,16,128).mean(2)
    ready=[first(row>0) for row in savings[:,:,2]]
    selected=[first(row>=.75) for row in use]
    return dict(saved=savings.tolist(),align=alignment.tolist(),use=use.tolist(),
                ready=ready,selected=selected,mean=savings.mean(0).tolist(),
                agreement=alignment.mean(0).tolist(),correct=use.mean(0).tolist())


if __name__=='__main__':
    result={}
    for w in WORLDS:
        records=[load(s,w,'Connected') for s in SEEDS]
        for k,t in [('Change',B),('Return',2*B)]:
            a=replay(records,t)
            result[w+' '+k]=a
            print(w,k,'first 4 bins',np.round(a['mean'][:4],3),'alignment',np.round(a['agreement'][0],3))
            for f in ['ready','selected']:
                x=[z for z in a[f] if z is not None]
                print(f,len(x),np.median(x) if x else None)
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
