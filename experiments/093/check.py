from score import *
z=json.loads((BASE/'summary.json').read_text())
def eq(x,y):np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-10)
draw=np.random.default_rng(893).choice(16,(20000,16))
def independent(x):
    return [x.mean(),*np.quantile(x[draw].mean(1),[.025,.975]),int(sum(x>0)),np.median(x),x.min(),int(89300+np.argmin(x))]
assert len(list((BASE/'runs').glob('*.npz')))==16
for i in range(16):
    a=read(i)
    with np.load(BASE/'superseded'/'runs'/f'{i:02d}.npz') as prev:
        for key in ['actor','world_sha','start','best','weights','hc','residual','before','factual_sha']:
            np.testing.assert_array_equal(a[key],prev[key])
        for key in ['maps','actions','cost','effect']:
            np.testing.assert_array_equal(np.delete(a[key],[7,8],axis=-2 if key in ['maps','actions'] else -1),
                                          np.delete(prev[key],[7,8],axis=-2 if key in ['maps','actions'] else -1))
        np.testing.assert_array_equal(a['actions'][:,:,:,8],prev['actions'][:,:,:,8])
        np.testing.assert_array_equal(a['fast'][:,:382],prev['fast'][:,:382])
        np.testing.assert_array_equal(a['persistent'][:,:384],prev['persistent'][:,:384])
    assert not a['actor'][:,384:,:,-1].any()
    np.testing.assert_array_equal(a['action'],a['actions'][np.arange(4)[:,None],a['times']//32,a['times']%32])
    assert np.isfinite(a['cost']).all() and np.isfinite(a['effect']).all()
for k,l in enumerate(LABELS):
    a=group(k);q=z[l]
    indices=dict(All=range(128),First=range(8),Novel=[16*j+i for j in range(8) for i in range(8)],
        JointLate=[16*j+i for j in range(8) for i in range(4,8)],ReturnLate=[16*j+i for j in range(8) for i in range(12,16)],
        Early=[8*j+i for j in range(16) for i in range(2)])
    eq(a['before'],q['before'])
    h=a['hc'].mean(1)
    eq(independent(h[:,1]-h[:,0]),q['helpers']['saving']);eq(h,q['helpers']['raw']);eq(h.mean(0),q['helpers']['mean'])
    for field in ['cost','effect','active']:
        assert a[field].shape==(16,128,K)
        eq(a[field].mean(0),q[field]['curve'])
        for w,t in indices.items():
            u=a[field][:,t].sum(1)/len(t)
            vals=q[field][w]
            eq(u,vals['raw']);eq(u.mean(0),vals['mean'])
            for label,f in vals.items():
                if '_' in label:
                    x,y=map(NAMES.index,label.split('_'))
                    eq(independent(u[:,y]-u[:,x]),f)
    print('checked',l)
