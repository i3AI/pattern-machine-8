from run import *
def verify(i):
    l,d,solo=job(i);y,s=stream(l,d,solo)
    r=read(i)
    assert r['input'].tobytes()==digest(y,s)
    assert (np.sort(s[:,:,:8],axis=2)==np.arange(8)).all()
    np.put_along_axis(y,s[:,:,1:2],123.,axis=2)
    out=execute(y,s,solo)
    for name,v in out.items():assert np.array_equal(v,r[name]),name
    if not solo:
        assert (r['choice'][:,:,1]==s[:,:,2]).all()
        mask=s[:,:,8].astype(bool)
        assert (r['choice'][mask]==s[:,:,2][mask][:,None]).all()
    np.testing.assert_equal(((r['choice'][:,:,:,None]==s[:,:,None,2:8]).sum(3)),1)
    print(i,'hidden replay passed',flush=True)
if __name__=='__main__':verify(int(sys.argv[1]))
