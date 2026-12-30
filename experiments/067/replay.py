from run import *
d,c=JOBS[int(sys.argv[1])]
for a in batch(d,c,True):
    z=load(a['seed'],d,c)
    assert z.keys()==a.keys()
    for k,v in a.items():np.testing.assert_array_equal(z[k],v)
print(c,d,'exact replay with missing sensor and panel feedback',flush=True)
