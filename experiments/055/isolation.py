from run import *

if __name__=='__main__':
    c=CASES[int(sys.argv[1])]
    for a in run(SEEDS,c,'Changed',hide_test=True):
        z=load(a['seed'],c,'Changed')
        for k,v in a.items():
            if k in ['out','jointOut']:
                if k=='out':
                    np.testing.assert_array_equal(v[:G],z[k][:G])
                    np.testing.assert_array_equal(v[R:],z[k][R:])
                    diff=v[G:R]-z[k][G:R]
                else:diff=v-z[k]
                np.testing.assert_allclose(diff,100,atol=1e-5)
            else:np.testing.assert_array_equal(v,z[k])
    print(c,'changing hidden truth by 100 had no effect on decisions, fits or predictions')
