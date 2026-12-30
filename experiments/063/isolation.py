import sys,run as sim
from run import *
k=int(sys.argv[1])
def masked(seed,i):
    a=generate(seed,i)
    if i==k:a['y'][:]=np.nan
    return a
sim.generate=masked
for seed,a in zip(SEEDS,simulate(SEEDS)):
    original=load(seed)
    for key in ['gate','pred']:
        for i,side in [(k,1),(1-k,0)]:
            x=a[key][i,side]
            assert np.isfinite(x).all()
            np.testing.assert_array_equal(x,original[key][i,side])
    np.testing.assert_array_equal(a['w'][1-k],original['w'][1-k])
print(DOM[k],'answers removed, predictions unchanged')
