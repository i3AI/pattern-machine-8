from run import *
p,c=JOBS[int(sys.argv[1])]
for a in batch(p,c,True):
    r=load(a['seed'],p,c)
    for k in r:
        if k in ['loss','y','fork']:assert np.isnan(a[k]).all()
        else:np.testing.assert_array_equal(a[k],r[k])
print(p,c,'unavailable panels isolated')
