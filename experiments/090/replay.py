from run import *
def replay(i):
    r=world(i);z=read(i)
    assert z['input'].tobytes()==digest(*r.values())
    for key in r:
        if key!='y':np.testing.assert_equal(r[key],z[key])
    mask=np.ones(r['y'].shape[:-1]+(2,),bool)
    v,b,s=np.indices(mask.shape[:3],sparse=True)
    mask[v[...,None],b[...,None],s[...,None],r['teach'],np.take_along_axis(r['label'],r['teach'],3)]=False
    assert (~mask).sum()==np.prod(mask.shape[:3])*4
    r['y'][...,6:][mask]=123.
    out=execute(r)
    for key,val in out.items():
        assert np.array_equal(val,z[key]),key
    print('replayed',i,flush=True)
if __name__=='__main__':replay(int(sys.argv[1]))
