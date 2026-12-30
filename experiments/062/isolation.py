import run as sim
from run import *
from release import dest,replay
original=inputs

def altered(seed,N,c):
    args=original(seed,N,c)
    args[5][-1,G:]+=10
    return args

if __name__=='__main__':
    i=int(sys.argv[1]);N,c=WIDTHS[i//2],CASES[i%2]
    sim.inputs=altered
    for seed in SEEDS:
        a=load(seed,N,c)
        perturbed=sim.run(seed,N,c)
        for name in ['teachers','msg','slope','action','state','base','coeff']:
            np.testing.assert_array_equal(a[name],perturbed[name])
        np.testing.assert_allclose(perturbed['y'][G:]-a['y'][G:],10)
        assert np.all(a['power'][:,2]==0) and np.all(a['coeff'][1:,2]==0)
    print(c,N,'hidden outcomes isolated')
