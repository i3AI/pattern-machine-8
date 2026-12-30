from run import *

if __name__=='__main__':
    k=int(sys.argv[1])
    c,r=CASES[k//2],REGIMES[k%2]
    for a in run(SEEDS,c,r,True):
        z=load(a['seed'],c,r)
        for key,y in a.items():
            if key=='out':
                np.testing.assert_array_equal(y[:G],z[key][:G])
                np.testing.assert_array_equal(y[R:],z[key][R:])
                np.testing.assert_allclose(y[G:R]-z[key][G:R],100,atol=1e-5)
            elif key=='probeOut':np.testing.assert_allclose(y-z[key],100,atol=1e-5)
            else:np.testing.assert_array_equal(y,z[key])
    print(c,r,'no hidden target leakage')
