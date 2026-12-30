"""Exploratory decomposition on each policy's own state. No policy learns."""
from verify import *
from score import summary
import json

def diagnose(seed,d,c):
    a=load(seed,d,c)
    x,mask,_,_,_,gain,eps,eta,ix=inputs(seed,d,c)
    intercept=[]
    b,s=rebuild(a,x,mask,intercept)
    const=np.array(intercept)
    check(s[1,G:,7],np.tile(const[0],(D-G,1)))
    # Rebuild the receiver state via the original simulator on recorded actions.
    states=[]
    for i in range(4):
        v,y=old.trajectory(ix[1],a['act'][1,:,i]*gain[1],eps[1],eta[1])
        check(y,a['y'][1,:,i])
        states.append(v[G:])
    v=np.stack(states,1)
    branch=[physical(ix[1],v,gain[1,G:,None]*sign,eps[1,G:,None],eta[1,G:,None])[1] for sign in [1,-1]]
    midpoint=(branch[0]+branch[1])/2
    effect=(branch[0]-branch[1])/2
    base=b[1,G:,:4]
    actual=s[1,G:,:4]
    mse=lambda e:(e**2).mean(-1)
    part=mse(midpoint-base)
    err=mse(effect-actual)
    muted=mse(effect-const)
    check(part+err,a['both'][1,G:,:4])
    check(err,a['effect'][1,G:,:4])
    raw=sum(mse(base+sign*const-val) for sign,val in zip([1,-1],branch))/2
    check(raw-part,muted)
    return np.stack([q.mean(0) for q in [part,err,muted,muted-err]],1)

if __name__=='__main__':
    data={}
    for d in WIDTHS:
        for c in CASES:
            arr=np.stack([diagnose(seed,d,c) for seed in SEEDS])
            obj=data[c+str(d)]={}
            for k,n in enumerate(NAMES[:4]):
                obj[n]=dict(raw=arr[:,k].tolist(),mean=arr[:,k].mean(0).tolist(),diff=summary(arr[:,k,3]))
                print(d,c,n,*['%.5f'%x for x in [*obj[n]['mean'],*obj[n]['diff'][1:4]]],flush=True)
    (BASE/'matched.json').write_text(json.dumps(data,allow_nan=False))
