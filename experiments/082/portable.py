"""Keep observed histories and all fast outputs, reconstruct two bulky redundant arrays."""
from run import *
def pack(s,n):
    r=read(s,n)
    for name in ('noise','slow'):r[name+'_sha']=digest(r.pop(name))
    np.savez_compressed(BASE/'portable'/path(s,n).name,**r)
def restore(s,n):
    with np.load(BASE/'portable'/path(s,n).name) as f:r=dict(f)
    args=setup(s,n)
    for k,v in args.items():
        if k!='noise':assert np.array_equal(r[k],v)
    r['noise']=args['noise']
    assert np.array_equal(digest(r['noise']),r.pop('noise_sha'))
    assert np.array_equal(simulate(r,world(r)[3]),r['x'])
    q=train(r['x'],r['trials'],ally(r,world(r)[0]))
    for k,v in q.items():
        if k!='slow':assert np.array_equal(v,r[k])
    r['slow']=q['slow']
    assert np.array_equal(digest(r['slow']),r.pop('slow_sha'))
    assert np.array_equal(digest(play(r)),r['digest'])
    if path(s,n).exists():
        w=read(s,n)
        assert set(w)==set(r) and all(np.array_equal(v,w[k]) for k,v in r.items())
    else:np.savez_compressed(path(s,n),**r)
    print(s,n,'verified',flush=True)
if __name__=='__main__':
    (BASE/'runs').mkdir(exist_ok=True)
    (BASE/'portable').mkdir(exist_ok=True)
    if sys.argv[1]=='pack':pack(*job(int(sys.argv[2])))
    restore(*job(int(sys.argv[2])))
