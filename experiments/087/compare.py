"""Preserve and compare only the differing policy from the superseded run."""
from score import *
def compare(i):
    s,k,d=job(i);r=read(s,k,d)
    with np.load(Path(sys.argv[2])/path(s,k,d).name) as a:
        save={}
        for key,v in r.items():
            if key in ('state','choice','port','horizon','pred','future','issued','cost','projection','w'):
                assert np.array_equal(np.delete(a[key],1,axis=0),np.delete(v,1,axis=0)),key
                save[key]=a[key][1]
            elif key in ('fast_sha','coeff_sha','obs_sha','pred_sha','future_sha'):save[key]=a[key]
            else:assert np.array_equal(a[key],v),key
        np.savez_compressed(BASE/'superseded'/path(s,k,d).name,**save)
if __name__=='__main__':compare(int(sys.argv[1]))
