"""Perturb both unavailable channels in full replays."""
import run
from run import *
original=inputs

def altered(seed,N,c):
    args=original(seed,N,c)
    args[0][0,H:]+=25
    args[5][-1,G:]+=10
    return args

if __name__=='__main__':
    i=int(sys.argv[1]);N,c=WIDTHS[i//2],CASES[i%2]
    run_module=sys.modules['run']
    run_module.inputs=altered
    for seed in SEEDS:
        a=load(seed,N,c)
        perturbed=run_module.run(seed,N,c)
        for name in ['contacts','pick','loss','source','base','goal','draw']:
            np.testing.assert_array_equal(a[name],perturbed[name])
        for name in ['msg','slope','action','state']:
            np.testing.assert_array_equal(np.delete(a[name],7,1),np.delete(perturbed[name],7,1))
        np.testing.assert_array_equal(a['teachers'][1:],perturbed['teachers'][1:])
        assert (a['action'][H:,7]!=perturbed['action'][H:,7]).any()
        np.testing.assert_allclose(perturbed['y'][G:,0]-a['y'][G:,0],10)
    print(c,N,'unavailable channels isolated')
