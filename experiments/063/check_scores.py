from run import *
import json
from numpy.testing import assert_allclose as check
z=json.loads((BASE/'summary.json').read_text())
rows=[load(seed) for seed in SEEDS]
index=np.random.default_rng(863).choice(len(SEEDS),size=(20000,len(SEEDS)))
def confirm(x,v):
    low,high=np.quantile(x[index].mean(1),[.025,.975])
    check(v,[x.mean(),low,high,(x>0).sum(),np.median(x),min(x),86300+x.argmin()],atol=1e-11)
for k,dom in enumerate(DOM):
    for b in [0,1]:
        a=z[dom+('Copy' if b else 'Learn')]
        lost=np.stack([np.mean((r['y'][k,:,None,:k+1]-r['pred'][k,b,:,:,:k+1])**2,-1) for r in rows])
        valid=[m for m in NAMES if m!=('Repeat' if b else 'Wrong')]
        for m in valid:
            check([h[:,:,NAMES.index(m)].mean() for h in np.split(lost,48,1)],a['curve'][m])
        for key,span in dict(Life=(0,D),First=(0,512),Initial=(3072,4096),Shift=(4096,4608),Sparse=(7168,8192),Back=(8192,8704),Return=(11264,12288),Write=None,Long=None).items():
            vals=[]
            for i,r in enumerate(rows):
                if span:
                    j=slice(*span)
                else:
                    ix=np.flatnonzero(r['zs'][k])
                    j=ix if key=='Write' else np.concatenate([np.arange(t+8,e,dtype=int) for t,e in zip(ix,np.r_[ix[1:],D])])
                    assert len(j)==a[key+'Count'][i]
                vals.append(lost[i,j].mean(0))
            if span:
                for l,s in enumerate(['last','zs']):
                    flag=np.stack([r[s][k,j] for r in rows])
                    for m in ['Carry','Relay']:
                        g=np.stack([r['gate'][k,b,j,l,NAMES.index(m)] for r in rows])
                        on,off=[(g*f).sum(1)/f.sum(1) for f in (flag,~flag)]
                        rec=a[key+s][m]
                        check([rec['on'],rec['off']],[on.mean(),off.mean()])
                        confirm(on-off,rec['gap'])
            v=dict(zip(NAMES,np.array(vals).T))
            for m in valid:
                check(v[m],a[key]['raw'][m])
                check(v[m].mean(),a[key]['mean'][m])
                confirm(1-v[m]/v['Zero'],a[key]['saving'][m])
            for c,val in a[key]['diff'].items():
                x,y=c.split('-')
                confirm(v[x]-v[y],val)
        print(dom,b,'statistics verified')
