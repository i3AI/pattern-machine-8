"""Independent per-policy costs, phase contrasts and paired interval audit."""
import json
from run import *

z=json.loads((BASE/'summary.json').read_text())
idx=np.random.default_rng(855).integers(20,size=(20000,20))
mult=np.stack([np.bincount(i,minlength=20) for i in idx])
phases=dict(original=(1792,2048),adapt=(3840,4096),first=(4096,4097),early=(4096,4224),
            later=(4224,4352),hidden=(4096,4352),reveal=(4352,4480),late=(4736,4864),back=(4864,5120),life=(0,5120))


def check(x,y):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
def verify(x,stats):
    lo,hi=np.quantile((mult@x)/20,[.025,.975])
    check([np.mean(x),lo,hi,sum(x>0),np.median(x),min(x),85500+int(x.argmin())],stats)


def recompute(s,c,r):
    a=load(s,c,r)
    with np.load(BASE/'runs'/f'{s}-{c}-{r}-fast.npz') as f:u,v=f['loss'].mean(0)/(N*8)
    def coverage(key,t,w):
        return sum(len(set(row.tolist())&set((N+np.flatnonzero(truth)).tolist()))
                   for truth,row in zip(a[w],a[key][t//32]))/16
    extra=dict(fast=u,corrected=v,feedback=(u-v)/u,lowerBefore=coverage('lower',G,'W'),
               lowerNew=coverage('lower',G,'V'),lower=coverage('lower',J,'V'),
               upper=coverage('open',J,'H'),relay=coverage('relay',J,'H'),
               shortcuts=np.count_nonzero(a['open'][128]>15)/24,
               activeShortcuts=np.count_nonzero(a['openJ'][128]*(a['open'][128]>15))/24)
    goal=a['goal']*.7
    def losses(x,goals):
        return np.stack([np.square(v.astype(float)-goals).sum(1)/8 for v in x.swapaxes(0,1)],1)
    out=losses(a['out'],goal)
    level=losses(a['level'],goal)
    forecast=losses(a['factual'],a['out'][:,8].astype(float))
    rows={k:dict(cost=out[i:j].mean(0),local=level[i:j].mean(0),forecast=forecast[i:j].mean(0))
          for k,(i,j) in phases.items()}
    signs=np.array([[.7 if not i&(1<<j) else -.7 for j in range(8)] for i in range(256)])
    rows['probe']=dict(cost=losses(a['jointOut'][0],signs).mean(0),local=losses(a['soloOut'][0],signs).mean(0))
    rows['returnProbe']=dict(local=losses(a['soloOut'][1],signs).mean(0))
    return rows,extra,out.reshape(40,128,9).mean(1)


assert len(list((BASE/'runs').glob('*.npz')))==160
for c in CASES:
    pairs={}
    for r in REGIMES:
        d=z[c+r]
        rows,misc,curves=zip(*(recompute(s,c,r) for s in SEEDS))
        check(d['curve'],np.mean(curves,0).T)
        for k in misc[0]:verify(np.array([x[k] for x in misc]),d['extra'][k])
        for k in rows[0]:
            for field in rows[0][k]:
                A=np.stack([x[k][field] for x in rows])
                methods=LOCAL if field=='local' else METHODS
                for i,col in enumerate(A.T):verify(col,d[k][field][methods[i]])
                if field=='forecast':continue
                check(A,d[k][field+'Raw'])
                for label,val in d[k][field+'Diff'].items():
                    i,j=map(methods.index,label.split('-'))
                    verify(A[:,i]-A[:,j],val)
                if field=='cost':
                    diff=A[:,4]-A[:,0]
                    if r=='Stable':pairs[k]=diff
                    else:verify(diff-pairs[k],z[c+'Interaction'][k])
        print(c,r,'verified')
