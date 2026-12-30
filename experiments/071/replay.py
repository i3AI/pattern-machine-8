from run import *
p,c=JOBS[int(sys.argv[1])]
for data in batch(p,c,True):
    r=load(data['seed'],p,c)
    assert r.keys()==data.keys()
    for k in r:
        if k in ('y','fork','alt'):assert np.isnan(data[k]).all()
        elif k=='loss':
            assert np.isnan(data[k][:,:,:2]).all()
            np.testing.assert_array_equal(data[k][:,:,2],r[k][:,:,2])
        else:np.testing.assert_array_equal(data[k],r[k])
print(p,c,'panel labels withheld')
