from separate import *
from numpy.testing import assert_allclose as check
base,extra=[json.loads((BASE/file).read_text()) for file in ['summary.json','extra.json']]
idx=np.random.default_rng(864).choice(16,(20000,16))
def confirm(x,r):
    lo,hi=np.quantile(x[idx].mean(1),[.025,.975])
    check([x.mean(),lo,hi,(x>0).sum(),np.median(x),x.min(),86400+x.argmin()],r,atol=1e-10)
for n in WIDTHS:
    for k,c in enumerate(DOM):
        m=base[c+str(n)];e=extra[c+str(n)]
        rows=[load(s,k,n) for s in SEEDS]
        a=[];b=[]
        for seed,row in zip(SEEDS,rows):
            with np.load(dest(seed,k,n)) as r:ex=r['pred']
            error=lambda x:np.sum((x-row['y'][:,None])**2,axis=2)/2
            a.append(error(row['pred']))
            b.append(error(np.concatenate([ex,row['pred'][:,[0,9]]],1)))
            if n==32:
                other=load(seed,k,8)
                for key in ['s','f','y']:np.testing.assert_array_equal(other[key],row[key])
        check(m['curve'],np.stack([z.mean((0,1)) for z in np.split(np.stack(a),48,axis=1)],1))
        for name,period in dict(Life=(0,24576),First=(0,512),Initial=(6144,8192),Shift=(8192,8704),
             Middle=(14336,16384),Back=(16384,16896),Return=(22528,24576),Delayed=None,Hold=None).items():
            q=m[name];u=e[name]
            j=[slice(*period) if period else np.flatnonzero((r['s'] & ~r['f']) if name=='Delayed' else ~r['s']) for r in rows]
            check(q['count'],[len(x[l]) for x,l in zip(a,j)])
            for d,values,methods in [(q,a,NAMES),(u,b,EXTRA+['Stack','Repeat'])]:
                raw=np.stack([x[l].mean(0) for x,l in zip(values,j)])
                check(d['raw'],raw)
                table=dict(zip(methods,raw.T))
                if d is q:
                    for model,x in table.items():
                        check(x.mean(),q['mean'][model])
                        confirm(1-x/table['Zero'],q['saving'][model])
                else:check(raw.mean(0),u['mean'])
                for key,r in d['diff'].items():
                    i,h=key.split('-')
                    confirm(table[i]-table[h],r)
            if period:
                for flag,col in [('f',0),('s',5)]:
                    z=np.stack([r[flag][j[0]] for r in rows])
                    g=np.stack([r['g'][j[0],col:col+5] for r in rows]).astype(float)
                    on,off=[(g*t[:,:,None]).sum(1)/t.sum(1)[:,None] for t in [z,~z]]
                    for l,model in enumerate(NAMES[:5]):
                        row=q['gates'][flag][model]
                        check([on[:,l].mean(),off[:,l].mean()],[row['on'],row['off']])
                        confirm(on[:,l]-off[:,l],row['gap'])
        print(c,n,'all scores verified')
