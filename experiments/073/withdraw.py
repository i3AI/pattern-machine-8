from score import *
def probe(s,n,d):
    a=draw(s,n,d); own=read(s,n,d,0); source=read(s,n,1-d,0)
    mask={k:a[k] for k in ['tag','content','key','ties','context','request']}
    t=np.arange(N)
    branches=[]
    for freeze in [('pw',),('rw',),('pw','rw')]:
        z={k:source[k].copy() for k in ['pw','rw']}
        for k in freeze:z[k][32:]=z[k][32]
        r=operate(mask,z)
        branches.append(r)
    w=np.stack([x['win'] for x in branches],axis=1)
    g=np.stack([x['gain'] for x in branches],axis=1)
    assert (w[:2048]==own['win'][:2048,-1:]).all()
    assert (w[:,1]==own['win'][:,-1]).all()
    assert (w[:,0]==w[:,2]).all()
    np.testing.assert_array_equal(g[:2048],np.repeat(own['gain'][:2048,-1:],3,axis=1))
    result=a['content'][t[:,None],w]*g[...,None]*(w>=0)[...,None]
    idx=s-SEEDS.start
    np.savez_compressed(BASE/'withdraw'/path(s,n,d,0).name,win=w.astype(np.int8),gain=g)
    ref=predictions(a,own)
    loss=((np.concatenate([result,ref[:,[11,5,9]]],axis=1)-a['target'][:,None])**2).mean(2)
    return np.array([loss[1024:2048].mean(0),loss[3072:4096].mean(0),loss[5120:].mean(0)])
if __name__=='__main__':
    out={}
    for n in SIZES:
        for d,name in enumerate(DOM):
            k=name+str(n);out[k]={}
            x=np.stack([probe(s,n,d) for s in SEEDS])
            y=100*(1-x/x[:,:,-1:])
            for j,w in enumerate(['StartLate','SwapLate','ReturnLate']):
                m=y[:,j]
                out[k][w]=dict(raw=m.tolist(),stats=[stats(v) for v in m.T],drop=[stats(m[:,3]-v) for v in m.T[:3]])
                print(k,w,m.mean(0).round(3),flush=True)
    (BASE/'withdraw.json').write_text(json.dumps(out,allow_nan=False))
