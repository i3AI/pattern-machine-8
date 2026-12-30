from run import *
class Additional(Loop):
    def combine(self,revised,z,f):
        super().combine(revised,z,f)
        revised[:,0]=.5*z[:,0]
        revised[:,2]=.5*(z[:,2]+f[:,2]) # Forecast in slot 2 already shifted.

def file(s,d,c):return BASE/'extra'/path(s,d,c).name
def get(s,d,c):
    with np.load(file(s,d,c)) as f:return dict(f)
def select(a):
    return {k:(v[[0,2]] if k=='reader' else v[:,[0,2]]) for k,v in a.items()
            if k in ('cmd','loss','reader','x','y','pred','prior','code','effect')}
if __name__=='__main__':
    d,c=JOBS[int(sys.argv[1])]
    for a in batch(d,c,True,Additional):
        old=load(a['seed'],d,c)
        for k in ['cmd','loss','pred','code','effect']:
            np.testing.assert_array_equal(a[k][:,[1,3,4,5,6,7,8]],old[k][:,[1,3,4,5,6,7,8]])
        np.savez_compressed(file(a['seed'],d,c),**select(a))
    print(d,c,'extra saved',flush=True)
