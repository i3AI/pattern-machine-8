from run import *
p,c=JOBS[int(sys.argv[1])]
for a in batch(p,c,True):
    z=load(a['seed'],p,c)
    assert z.keys()==a.keys()
    for k,v in a.items():np.testing.assert_array_equal(z[k],v)
print(c,p,'exact replay with missing sensor and panel feedback',flush=True)
