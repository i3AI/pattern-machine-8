import json
import numpy as np
from run import METHODS,SEEDS,BASE,CASES,B,N,P,readouts,load
from pm8.partial import innovation
from pm8.affiliation import sensitivity,dot


def probe(a):
    t=2*B
    q=int(a['fault'])
    state=a['state'][8]
    u=state[:,:24].reshape(P,12,2)
    w=state[:,24:72].reshape(P,12,2,2)
    x,y=a['x'][t],a['y'][t]
    h=sensitivity(w,x)
    local=dot(u,x)
    f=a['states'][t,:,2].astype(float)
    s=(f[:,None]+innovation(h[:,4:8],y[4:8]-local[:,4:8],f[:,None])).clip(-2,2)
    out=local[:,None,:4]+s@h[:,:4].transpose(0,2,1)
    views=readouts(a)
    np.testing.assert_allclose(out[np.arange(P),a['pick'][t]],views[t,:,0,0],atol=1e-6)
    np.testing.assert_allclose(out[:,a['ref'][t]-4],views[t,:,1,0],atol=1e-6)
    blind=y[:4]*0+local[:,:4]+dot(h[:,:4],f[:,None])
    forecasts=np.concatenate([out.transpose(1,0,2),blind[None]],0)
    loss=((forecasts-y[:4])**2).sum(2)
    base=np.sum((local[0,:4]-y[:4])**2)
    def point(idx):
        return [loss[idx].mean(0).tolist(),float(base)]
    idx=np.arange(4)
    res={'Every channel':point(idx),'Designated':point([q]),
         'Others':point(idx[idx!=q]),'Blind':point([4])}
    sl=slice(t-1024,t)
    flag=a['ref'][sl]==q+4
    for name,mask in [('Designated',flag),('Others',~flag)]:
        target=a['y'][sl,:4][mask]
        b=float(((a['local'][sl,:4][mask]-target)**2).sum())
        for k in [1,2]:
            z=views[sl,:,k,0][mask]
            res['Absent '+name+(' blind' if k==2 else '')]=[((z-target[:,None])**2).sum((0,2)).tolist(),b]
    return dict(draw=int(a['ref'][t]-4==q),windows=res,pred=out.tolist())


if __name__=='__main__':
    results={}
    for c in CASES:
        rows=[probe(load(s,c)) for s in SEEDS]
        v={}
        print(c,'designated',sum(r['draw'] for r in rows))
        for k in rows[0]['windows']:
            num,den=zip(*(a['windows'][k] for a in rows))
            v[k]=(1-np.sum(num,0)/sum(den)).tolist()
            print(k,np.round(np.array(v[k])*100,2))
        results[c]=dict(rows=rows,pooled=v)
    (BASE/'diagnostic.json').write_text(json.dumps(results,separators=(',',':'),allow_nan=False)+'\n')
