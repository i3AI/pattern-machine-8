from run import *
masks=importlib.import_module('experiments.078.score').masks
cases={m+str(k):(k,d) for k in [8,32] for d,m in enumerate(['Motion','Tone'])}
P=np.eye(12)[np.random.default_rng(885).integers(12,size=(20000,12))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(P@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),int(SEEDS[x.argmin()])]
pairs=[(0,j) for j in range(1,13)]+[(9,6),(4,5)]+[(j,6) for j in [1,2,3,4,5,7,8]]+[(1,4),(1,2)]
def name(i,j):return NAMES[i]+NAMES[j]
def collision(r,m):
    # Count pairs from different objects. All visits to an object share a family.
    def pairs(idx):
        count=np.bincount(idx.astype(int))
        return int(count@(count-1)//2)
    obj=r['obj'][m].astype(int);fam=r['family'][m].astype(int)
    same=pairs(fam)-pairs(obj);diff=len(fam)*(len(fam)-1)//2-pairs(fam)
    out=[]
    for code in r['best'][:,m]:
        a=pairs(fam*36+code)
        out.append([(a-pairs(obj*36+code))/same,(pairs(code)-a)/diff])
    return out
def pack(x):
    return np.concatenate([x[:,:12],x[:,12:].mean(1,keepdims=True)],1)
def row(s,k,d):
    r=read(s,k,d)
    gain=r['reward'][np.arange(N),r['choice']]
    err=(gain-r['pred'])**2
    hit=r['port']==np.abs(r['truth']).argmax(-1)[:,None]
    doc={}
    for key,m in masks(r).items():
        if key in ('New','Repeat'):continue
        assert m.any()
        v=pack(gain[...,m].mean(-1))
        doc[key]=dict(count=int(m.sum()),work=r['work'][m].mean(),energy=r['energy'][m].mean(),
            payoff=v,regret=r['reward'][m].max(-1).mean()-v,mse=pack(err[...,m].mean(-1)),hit=hit[...,m].mean(-1),
            coverage=(r['reply'][m]>=0).mean(),overlap=r['overlap'][:,m].mean(1),
            changed=(r['best'][:,m]!=r['revised'][:,m]).mean(1))
        if key in ('First','Life'):doc[key]['pairs']=collision(r,m)
    return doc
def summarize(k,d):
    rows=[row(s,k,d) for s in SEEDS]
    out={}
    for key in rows[0]:
        raw={x:np.stack([a[key][x] for a in rows]) for x in rows[0][key]}
        v=raw['regret']
        cmp={}
        for label,a in zip(['Linked','Private','Difference'],[v[:,0],v[:,1],v[:,0]-v[:,1]]):
            cmp[label]={name(i,j):stat(a[:,j]-a[:,i]) for i,j in pairs}
        out[key]=dict(raw={x:y.tolist() for x,y in raw.items()},means={x:y.mean(0).tolist() for x,y in raw.items()},**cmp)
    return out
def tests(z):
    def ok(w,n,c='Linked',tol=0):return z[w][c][n][1]>-tol
    checks={w+comp:ok(w,comp) for w in ('First','Life') for comp in ('PartWhole','PartFixed','PartRaw','PartPool','PartRecall','PartDual','PartShift','PartUniform','PartNow','RawLate','LateDual')}
    checks.update(Family=ok('First','FamilyDual'),Mute=ok('Updated','PartMute'))
    for w in ('First','Life'):checks[w+'Specific']=ok(w,'PartUniform','Difference')
    for i in [0,1,2,3,4,5,7,8]:
        for w in ('EarlyChange','EarlyReturn','Return','Life'):
            checks[w+name(i,6)+'Tolerance']=ok(w,name(i,6),'Private' if w=='Life' else 'Linked',.05)
    return checks
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==48
    Z={key:summarize(*args) for key,args in cases.items()}
    (BASE/'summary.json').write_text(json.dumps(Z,allow_nan=False))
    for key,z in Z.items():
        print(key,'passed',[n for n,x in tests(z).items() if x and not n.endswith('Tolerance')])
        for w in ['First','Life','Updated','Long','Short','Return']:
            print(w,np.round(z[w]['means']['regret'][0],4))
            if w in ('First','Life'):print('hit',np.round(z[w]['means']['hit'][0],3),'pairs',np.round(z[w]['means']['pairs'],3))
