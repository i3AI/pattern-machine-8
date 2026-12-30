from run import *
def file(s,p,c):return BASE/'fixed'/path(s,p,c).name
def get(s,p,c):
    with np.load(file(s,p,c)) as f:return dict(f)
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for rec in batch(p,c,True,True):
        old=load(rec['seed'],p,c)
        for k in ('basis','reader','gain','benefit'):np.testing.assert_array_equal(rec[k],old[k])
        for k in ('cmd','loss'):np.testing.assert_array_equal(rec[k][:L-G-1],old[k][:L-G-1])
        np.testing.assert_array_equal(rec['cmd'][:L-G],old['cmd'][:L-G])
        np.savez_compressed(file(rec['seed'],p,c),**rec)
    print(p,c,'counterfactual saved',flush=True)
