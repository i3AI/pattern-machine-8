from score import *
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-11)
draw=np.random.default_rng(892).choice(16,(20000,16))
def ci(x):
    return [x.mean(),*np.quantile(x[draw].mean(1),[.025,.975]),int(sum(x>0)),np.median(x),x.min(),int(89200+np.argmin(x))]
z=json.loads((BASE/'summary.json').read_text())
assert len(list((BASE/'runs').glob('*.npz')))==len(list((BASE/'evidence').glob('*.npz')))==48
for k in range(12):
    a=group(k);q=z[LABELS[k//3]][SCENES[k%3]]
    assert a['times'].shape==(16,10) and a['y'].shape==(16,10,6,6)
    for key in ('cost','effect','helperCost','totalLoss','zero'):
        v=a[key]
        assert np.isfinite(v).all() and v.shape[:2]==(16,32)
        eq(q[key]['line'],v.mean(0))
        for window,(l,r) in dict(Before=(1024,1536),All=(1536,4096),Changed=(2816,4096),Late=(3456,4096),Early=(2816,2944)).items():
            t=np.arange(0,4096,128)
            mask=(t>=l)&(t<r)
            x=v[:,mask].sum(1)/mask.sum()
            u=q[key][window]
            eq(x,u['raw']);eq(x.mean(0),u['mean'])
            for pair,stats in u.items():
                if pair in ('raw','mean'):continue
                i,j=pair.split('_')
                if key in ['cost','effect']:diff=x[:,NAMES.index(j)]-x[:,NAMES.index(i)]
                else:
                    col=int(i=='Sense')
                    diff=(x[:,2] if key=='helperCost' else a['zero'][:,mask,col].mean(1))-x[:,col]
                eq(ci(diff),stats)
    for j,val in enumerate(q['cumulative']):
        x=a['cost'][:,22:23+j].mean((0,1))
        eq(x[5]-x[0],val)
    eq(a['cost'][:,:12],np.repeat(a['cost'][:,:12,:1],6,axis=2))
    if k%3==2:
        twin=group(k-2)
        for field in ('cost','effect','helperCost','totalLoss','zero'):eq(a[field][:,:22],twin[field][:,:22])
    print('checked',k,flush=True)
