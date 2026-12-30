"""Labelled diagnostic on frozen calibration data. No learning feedback."""
import numpy as np,sys,json
from pm8.unit import bias,ridge,features,taps,H
from verify import run,raw,B,base
from experiment import mse
def probe(seed):
    result=[]
    def observe(z,t):
        x=np.column_stack((z[0],z[1]))
        f=bias(features(x));a=slice(16*B,20*B)
        h=f@ridge(f[a],t[2][a])
        j=np.arange(16*B+5,20*B-H)
        d=ridge(bias(taps(h,j)),t[2][j+H])
        for k in range(20,96):
            j=np.arange(k*B,(k+1)*B)
            q=bias(taps(h,j))
            y=t[2][j+H]
            local=ridge(q[:512-H],y[:512-H])
            result.append(dict(block=k,now=mse(h[j],t[2][j]),future=mse(q@d,y),refit=mse(q[512:]@local,y[512:]),half=mse((q@d)[512:],y[512:])))
    r=run(seed,'anchor','ordered',observer=observe)
    old=raw(seed,variant='ordered')
    np.testing.assert_allclose([v['future'] for v in r],[v['future'] for v in old],atol=1e-7)
    out=base/'diagnostic'/f'{seed}_probe.json'
    out.write_text(json.dumps(result))
if __name__=='__main__':probe(int(sys.argv[1]))
