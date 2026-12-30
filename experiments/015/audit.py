"""Independent evaluator. The pre-competition route audit is exploratory."""
import sys
import numpy as np
from run import BASE,B,N,PACKET,PACKETS,DOMAINS,world,block


def load(s,d):
    with np.load(BASE/'runs'/f'{s}_{d}.npz') as f:
        return dict(f)


def expand(x):
    ii,jj=np.triu_indices(x.shape[1])
    return np.column_stack((x,x[:,ii]*x[:,jj]*np.where(ii==jj,1.,np.sqrt(2.))))


def emit(x,weights):
    z=(x-weights[:,0]) @ weights[:,1:]
    return np.rint((z.clip(-3,3)+3)*10.5)/10.5-3


def predict(u,history,context):
    params=u[:390].reshape(2,65,3)
    codes=[emit(x,w) for x,w in zip(history,params)]
    base=context @ u[390:416].reshape(13,2)
    projection=np.column_stack((u[416:430],u[430:458].reshape(14,2)))
    z=emit(expand(np.hstack(codes)),projection)
    return base+np.column_stack((z,np.ones(len(z)))) @ u[458:].reshape(3,2)


def audit(seed,d):
    a=load(seed,d)
    x,y,_,changes,task=world(seed,d)
    bank=a['stored'][:,0]
    first=bank[10]
    second=bank[21]
    required=np.union1d(first,second)
    # Replay the very same immutable readers on both returning contexts.
    loss=np.empty((5,N))
    for i in range(32):
        idx=block(i)
        ctx=np.column_stack([*[y[idx-j] for j in range(6)],np.ones(B)])
        local=[expand(np.hstack([stream[idx-j] for j in range(5)])) for stream in x]
        base=ctx @ a['routes'][i,390:416].reshape(13,2)
        error=lambda v:((v-y[idx+1])**2).mean(1)
        sl=slice(i*B,(i+1)*B)
        calculated={k:error(predict(a['routes'][k],local,ctx)) for k in
                    np.union1d(required,a['selected'][i,0]) if k>=0}
        calculated[-1]=error(base)
        for j,k in enumerate(np.r_[first,second]):
            loss[j,sl]=calculated[k]
        decision=np.repeat(a['selected'][i,0],PACKET)
        loss[4,sl]=sum((decision==k)*v for k,v in calculated.items())
        np.testing.assert_allclose(error(base).reshape(-1,PACKET).sum(1),a['packet_loss'][-1,i*PACKETS:(i+1)*PACKETS])
    np.testing.assert_allclose(loss[2:4].reshape(2,-1,PACKET).sum(2),a['old_packet'])
    np.testing.assert_allclose(loss[4].reshape(-1,PACKET).sum(1),a['packet_loss'][0])
    return_ix=np.arange(N)>=changes[1]

    # Score the entire returning stream by rule including incomplete final visits.
    yref=[]
    for i,u in enumerate(a['routes']):
        idx=block(i)
        ctx=np.column_stack([*[y[idx-j] for j in range(6)],np.ones(B)])
        yref.append(((ctx @ u[390:416].reshape(13,2)-y[idx+1])**2).mean(1))
    ref=np.concatenate(yref)
    masks=[return_ix&(task==k) for k in range(2)]
    def savings(m):
        return 1-loss[:,m].sum(1)/ref[m].sum()
    before=savings(slice(9*B,10*B))[:2]
    before[first<0]=-np.inf
    best=int(np.argmax(before))
    assert first[best]>=0
    # Descriptive eviction audit. At the first removal of the stronger A version,
    # what was the scored advantage over dropping the other old version instead?
    removal=next((i for i in range(10,21) if first[best] not in bank[i+1]),-1)
    advantage=0.
    if removal>=0:
        i=removal
        old=bank[i]
        new=bank[i+1]
        assert set(old)==set(first) and len(set(new)-set(old))==1
        idx=block(i)
        ctx=np.column_stack([*[y[idx-j] for j in range(6)],np.ones(B)])
        local=[expand(np.hstack([stream[idx-j] for j in range(5)])) for stream in x]
        def score(ids):
            predictions=[ctx @ a['routes'][i,390:416].reshape(13,2)]
            predictions.extend(predict(a['routes'][k],local,ctx) for k in ids)
            losses=((np.stack(predictions)-y[idx+1])**2).reshape(3,-1,PACKET,2).mean((2,3))
            decision=losses[:,:-1].argmin(0)
            return 1-losses[decision,np.arange(1,len(decision)+1)].sum()/losses[0,1:].sum()
        alternate=np.array([first[best],i])
        advantage=score(new)-score(alternate)
        assert advantage>=-1e-12
    return dict(removal=removal,advantage=advantage,by_rule=np.stack([savings(m) for m in masks]),before=before,
                incumbent=first[best],slot=best,
                counts=np.array([m.sum() for m in masks]))


if __name__=='__main__':
    s=int(sys.argv[1])
    for d in DOMAINS:
        np.savez_compressed(BASE/'checks'/f'{s}_{d}.npz',**audit(s,d))
