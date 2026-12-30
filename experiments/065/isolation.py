from run import *
d,c=jobs(int(sys.argv[1]))
for r in batch(d,c,True):
    a=load(r['seed'],d,c)
    for key in ['pre','prior','code','pick','cmd','pred','act','branches']:
        np.testing.assert_array_equal(a[key],r[key])
    assert np.isnan(r['y'][G:H]).all()
    for j in [slice(G),slice(H,D)]:np.testing.assert_array_equal(a['loss'][j],r['loss'][j])
print(c,d,'all missing panels isolated')
