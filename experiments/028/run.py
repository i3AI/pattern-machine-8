"""Test allocation using the 027 acquisition, detector, fork and clock."""
import ctypes,importlib.util,sys
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prior',BASE.parent/'027'/'run.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
world,detect,params,outputs=prior.world,prior.detect,prior.params,prior.outputs
N,K,M=prior.N,prior.K,prior.M
WORLDS,CASES,ORDERS=prior.WORLDS,prior.CASES,prior.ORDERS
SEEDS=range(82800,82820)
METHODS=['Select','Whole','Wide','Always','True route','Expert','Old','Invert','Local','Copy']
FIELDS=['address','hit','alarm','distance','limit','odds','use','recognized','n0','n1',
        'old_gain','new_gain','score','enabled','visits','cells','rows']


def learner(seed,samples,bounds,labels):
    lib=ctypes.CDLL(str(BASE/'context.so'))
    func=lib.route
    func.argtypes=[ctypes.c_int,ctypes.c_int]+8*[ctypes.c_void_p]
    func.restype=None
    n,d=samples.shape
    assert d in (1,2) and samples.dtype==np.float64 and bounds.dtype==np.int32
    assert (np.diff(bounds)>0).all() and bounds[-1]==n and bounds[0]>12000
    assert labels.shape==(n,) and labels.dtype==np.int32 and np.isin(labels,[0,1]).all()
    p=np.zeros((n,M,d))
    log=np.empty((n,len(FIELDS)))
    arrays=[bounds,samples,*params(seed,d),labels,p,log]
    assert all(a.flags.c_contiguous for a in arrays)
    func(d,len(bounds)-1,*[a.ctypes.data for a in arrays])
    return p,log


def execute(seed,domain,case,order):
    a=world(seed,domain,case,order)
    t,b=detect(a)
    labels=(a['m'][np.searchsorted(a['starts'],t,side='right')-1]!=a['m'][0]).astype(np.int32)
    p,log=learner(seed,a['x'][t],b,labels)
    data=outputs(a,t,b,p)
    ix=data['query'].clip(min=0)
    return dict(seed=seed,domain=domain,case=case,order=order,times=t,bounds=b,labels=labels,
                content=p.astype('f'),log=log.astype('f'),state=log[ix],forecast=p[ix],**data)


def path(s,d,c,o):
    return BASE/'runs'/f'{s}_{d}_{c}_{o}.npz'


if __name__=='__main__':
    s=int(sys.argv[1])
    for d in WORLDS:
        for c in CASES:
            for o in ORDERS:
                np.savez_compressed(path(s,d,c,o),**execute(s,d,c,o))
    print(s,flush=True)
