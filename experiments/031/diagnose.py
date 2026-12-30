import ctypes,json,sys
import numpy as np
from run import BASE,N,SEEDS,CELLS,DST,load,pairs
from score import ci
K=2048


def file(s,w,g):
    return BASE/'diagnostics'/f'{s}_{w}_{g}.npz'


def diagnose(a):
    f=ctypes.CDLL(str(BASE/'diag.so')).inspect
    f.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6
    f.restype=None
    pred=np.empty((K,6,3,3))
    ratio=np.empty(K)
    x=a['x'].astype(float)*.3
    train=pairs(x,a['schedule'])
    arrays=[a['init'],a['schedule'],train,x,pred,ratio]
    assert all(v.flags.c_contiguous for v in arrays)
    f(N,N-K,*[v.ctypes.data for v in arrays])
    np.testing.assert_array_equal(pred[:,:,0].astype('f'),a['pred'][-K:,:,0])
    return dict(pred=pred.astype('f'),ratio=ratio)


def measure(a,z):
    p=z['pred'].astype(float)
    y=a['x'][-K:,DST].astype(float)*.3
    loss=((p-y[:,:,None])**2).sum((0,3))
    saved=1-loss/(y*y).sum((0,2))[:,None]
    amp=np.sqrt((p[:,:2]**2).sum((0,1,3))/(y[:,:2]**2).sum())
    sat=(abs(p[:,:2])>=2.0999).mean((0,1,3))
    return np.r_[z['ratio'].mean(),saved[:2].min(0),saved[2:].min(0),amp,sat]


def summary(cell):
    rows=[]
    for s in SEEDS:
        with np.load(file(s,*cell)) as z:rows.append(measure(load(s,*cell),z))
    v=np.array(rows)
    return dict(rows=v.tolist(),mean=v.mean(0).tolist(),
                contrasts=[ci(v[:,j]-v[:,1]) for j in [2,3]])


if __name__=='__main__':
    if '--replay' in sys.argv:
        (BASE/'diagnostics').mkdir(exist_ok=True)
        for cell in CELLS:
            for s in SEEDS:
                np.savez_compressed(file(s,*cell),**diagnose(load(s,*cell)))
    result={' '.join(cell):summary(cell) for cell in CELLS}
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,r in result.items():print(k,np.round(r['mean'],4),np.round(r['contrasts'],4))
