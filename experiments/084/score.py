from run import *
masks=importlib.import_module('experiments.078.score').masks
cases={m+str(k):(k,d) for k in [8,32] for d,m in enumerate(['Motion','Tone'])}
P=np.eye(12)[np.random.default_rng(884).integers(12,size=(20000,12))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(P@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),int(SEEDS[x.argmin()])]
def pack(x):
    # raw sequence Dual ... Delay, Reverse, Silence and 4 separate uniform draws
    return np.concatenate([x[:,:9],x[:,10:].mean(1,keepdims=True),x[:,9:10]],1)
def row(s,k,d):
    r=read(s,k,d)
    gain=r['reward'][np.arange(N),r['choice']]
    err=(gain-r['pred'])**2
    hit=r['port']==np.abs(r['truth']).argmax(-1)[:,None]
    doc={}
    for key,m in masks(r).items():
        if key in ('New','Repeat'):continue
        assert m.any()
        v=pack(gain[...,m].mean(-1));hitmean=hit[...,m].mean(-1)
        doc[key]=dict(count=int(m.sum()),work=r['work'][m].mean(),energy=r['energy'][m].mean(),
            payoff=v,regret=r['reward'][m].max(-1).mean()-v,mse=pack(err[...,m].mean(-1)),hit=hitmean)
    return doc
def summarize(k,d):
    rows=[row(s,k,d) for s in SEEDS]
    out={}
    for name in rows[0]:
        raw={key:np.asarray([a[name][key] for a in rows]) for key in rows[0][name]}
        v=raw['regret']
        cmp={}
        for label,a in zip(['Linked','Private','Difference'],[v[:,0],v[:,1],v[:,0]-v[:,1]]):
            cmp[label]={NAMES[j]:stat(a[:,j]-a[:,0]) for j in range(1,len(NAMES))}
            cmp[label]['ToldBare']=stat(a[:,3]-a[:,5])
            cmp[label]['FlatBare']=stat(a[:,3]-a[:,6])
            cmp[label]['RewardBare']=stat(a[:,3]-a[:,2])
        out[name]=dict(raw={x:y.tolist() for x,y in raw.items()},means={x:y.mean(0).tolist() for x,y in raw.items()},**cmp)
    return out
def tests(z):
    def ok(w,n,c='Linked',tol=0):return z[w][c][n][1]>-tol
    return {**{w+n:ok(w,n) for w,names in [('First','ToldBare Bare Random Uniform Delay Reverse Reward Flat'),('Life','Random Bare Reward Flat'),('Updated','Forget Silence'),('Return','Bare'),('EarlyChange','Bare'),('EarlyReturn','Bare')] for n in names.split()},
            'Specific':ok('First','Random','Difference'),'Cost':ok('Life','Bare','Private',.05)}
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==48
    Z={name:summarize(*args) for name,args in cases.items()}
    (BASE/'summary.json').write_text(json.dumps(Z,allow_nan=False))
    for key,z in Z.items():
        print(key,'fails',[n for n,x in tests(z).items() if not x])
        for w in ['First','Life','Updated','Long','Short','EarlyChange','Return']:
            print(w,np.round(z[w]['means']['regret'][0],4),'hit',np.round(z[w]['means']['hit'][0],3))
