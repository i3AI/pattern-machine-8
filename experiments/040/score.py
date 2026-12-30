import json
import numpy as np
from run import BASE,CASES,SEEDS,METHODS,ORDERS,inputs,mapping,load

BOOT=np.random.default_rng(840).integers(20,size=(20000,20))


def interval(v):
    return [v.mean().item(),*np.quantile(v[BOOT].mean(1),[.025,.975]).tolist()]


def measure(a):
    y=inputs(a)[:,: ,7:].transpose(0,3,1,2)
    e=a['pred'].astype(float)-y[:,:,:,None,:]
    loss=(e*e).mean(-1)
    bias=e.mean(-1)**2
    stable=~np.isin(a['perm'],[0,1,5,6,7,11])
    assert stable.sum()==6
    sets={'life':(slice(None),slice(None)),'affected':(~stable,slice(80,96)),
          'final':(slice(None),slice(112,128)),
          'stable':(stable,[32,96])}
    for i in range(4):
        sets['q'+str(i+1)]=(slice(None),slice(i*32,(i+1)*32))
        sets['late'+str(i+1)]=(slice(None),slice(i*32+16,(i+1)*32))
    for i in (32,96):
        for name,mask in [('stable',stable),('affected',~stable)]:
            sets[name+str(i)]=(mask,[i])
    raw={k:loss[:,mask][:,:,block].mean((1,2)) for k,(mask,block) in sets.items()}
    result={k:1-v/v[:,6:7] for k,v in raw.items()}
    b=bias.mean((1,2))
    result['mean']=(b[:,6:7]-b)/raw['life'][:,6:7]
    result['fluctuation']=result['life']-result['mean']
    for i in (32,96):
        for name in ('stable','affected'):
            k=name+str(i)
            result[k+'MSE']=raw[k]
    p=np.stack([mapping(a,t) for t in range(128)])
    loc=p[np.arange(128)[None,None,:,None,None],a['links']]
    recall=(((loc-p.T[None,:,:,None,None])%12==1)|((loc-p.T[None,:,:,None,None])%12==11)).sum(-1)/2
    result['neighbors']=recall.mean(1)
    result['trajectory']=loss.mean(1)
    result['mse']=raw['life']
    result['harm']=(loss>loss[:,:,:,6:7]).mean((1,2))
    return result


def summarize(records):
    d={k:np.stack([a[k] for a in records]) for k in records[0]}
    v=d['life'][:,0]
    gap={'fixed':v[:,0]-v[:,1],'lock':d['affected'][:,0,0]-d['affected'][:,0,3],
         'copy':v[:,0]-v[:,7],'order':v[:,0]-d['life'][:,1,0]}
    pooled={k:(1-d[k+'MSE'][:,0].sum(0)/d[k+'MSE'][:,0,6].sum()).tolist()
            for k in ('stable32','stable96','affected32','affected96')}
    joint=(v[:,0]>0)&(d['affected'][:,0,0]>0)&(d['stable'][:,0,0]>0)&(d['final'][:,0,4]>0)
    ci={k:interval(vals) for k,vals in gap.items()}
    tests=dict(geometry=v[:,2].mean()>=.05,life=v[:,0].mean()>=.05,
               variation=d['fluctuation'][:,0,0].mean()>=.03,
               fixed=ci['fixed'][1]>0,dense=v[:,5].mean()<.05 or v[:,0].mean()>=.6*v[:,5].mean(),
               copy=ci['copy'][1]>0,order=ci['order'][0]>=.05,shuffle=d['life'][:,1,0].mean()>=-.03,
               lock=ci['lock'][1]>0,stable32=pooled['stable32'][0]>0,stable96=pooled['stable96'][0]>0,
               old=d['final'][:,0,4].mean()>=.03,joint=joint.sum()>=16)
    return dict(gates={k:bool(x) for k,x in tests.items()},intervals=ci,pooled=pooled,
                joint=[int(s) for s,h in zip(SEEDS,joint) if h],
                lifetime=[[interval(v[:,i,j]) for j in range(8)] for i in range(2) for v in [d['life']]],
                average={k:x.mean(0).tolist() for k,x in d.items()},
                seeds={k:x.tolist() for k,x in d.items() if k not in ('neighbors','trajectory')})


if __name__=='__main__':
    out={}
    for c in CASES:
        r=summarize([measure(load(s,c)) for s in SEEDS])
        out[c]=r
        print(c,r['gates'],len(r['joint']),r['intervals'])
        for k in ('life','fluctuation','affected','final','harm'):
            print(k,np.round(r['average'][k][0],4))
        print('shuffle',np.round(r['average']['life'][1],4))
        print('pooled',{k:round(v[0],4) for k,v in r['pooled'].items()})
        print('neighbors',np.round(np.mean(r['average']['neighbors'][0],axis=0),4))
    (BASE/'summary.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
