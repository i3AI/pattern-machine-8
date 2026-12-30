import ctypes,json,sys
import numpy as np
from run import BASE,N,SEEDS,WORLDS,load
from score import score,intervals

EXTRA=['Separate','Credit','Scale','Shared','Delayed reading']
PAIRS=[(1,0),(3,2),(2,0),(3,1),(0,4)]


def replay(x):
    func=ctypes.CDLL(str(BASE/'factor.so')).factorial
    func.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
    func.restype=None
    assert x.flags.c_contiguous and x.dtype==np.float64
    z=np.empty((len(x)-1,len(EXTRA)))
    func(len(z),x.ctypes.data,z.ctypes.data)
    return z


def file(seed,name):
    return BASE/'diagnostics'/f'{seed}_{name}.npz'


def summarize(name):
    rows=[]
    gaps=[]
    for s in SEEDS:
        a=load(s,name)
        with np.load(file(s,name)) as f:
            z=f['pred']
        np.testing.assert_array_equal(z[:,0],a['pred'][:,2])
        gaps.append(float(np.max(abs(z[:,3]-a['pred'][:,5]))))
        rows.append(score({**a,'pred':np.column_stack([a['pred'][:,0],z])}))
    out={}
    for k in rows[0]:
        vals=np.array([r[k]['mse'] for r in rows])
        gain=1-vals[:,1:]/vals[:,:1]
        out[k]=dict(mean=gain.mean(0).tolist(),diffs=[intervals(gain[:,j]-gain[:,i]) for j,i in PAIRS])
    return dict(windows=out,gaps=gaps,rows=rows)


if __name__=='__main__':
    if '--replay' in sys.argv:
        (BASE/'diagnostics').mkdir(exist_ok=True)
        for name in WORLDS:
            for s in SEEDS:
                np.savez_compressed(file(s,name),pred=replay(load(s,name)['x']))
    result={k:summarize(k) for k in WORLDS}
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,r in result.items():
        print(k,max(r['gaps']))
        for w,v in r['windows'].items():print(w,np.round(np.array(v['mean'])*100,2))
        print('all differences',np.round(np.array(r['windows']['All']['diffs'])*100,2))
