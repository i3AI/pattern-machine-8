"""Lossless packaging of decisions and forecasts. Derived matrices replay by digest."""
from run import *
import argparse
def pack(out):
    out.mkdir(exist_ok=True,parents=True)
    for i in range(8):
        data=read(i)
        for name in ['bid','gain']:
            if name in data:data[name+'_digest']=np.array([digest(data.pop(name))],dtype='V32')
        np.savez_compressed(out/path(i).name,**data)
def expand(i):
    stored=BASE/'records'/path(i).name
    with np.load(stored) as all_data:
        saved=dict(all_data)
    if 'gain_digest' in saved:
        l,d,solo=job(i)
        data=execute(*stream(l,d,solo),solo)
        for name in ('gain','bid'):
            assert digest(data[name])==saved.pop(name+'_digest').tobytes()
        for name in data.keys()-{'gain','bid'}:assert np.array_equal(data[name],saved[name]),name
        saved.update(data)
    path(i).parent.mkdir(exist_ok=True)
    if path(i).exists():
        old=read(i)
        assert set(old)==set(saved) and all(np.array_equal(saved[k],old[k]) for k in old)
    else:np.savez_compressed(path(i),**saved)
    print(i,'records verified')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pack',type=type(BASE));p.add_argument('--expand',type=int)
    a=p.parse_args()
    if a.pack:pack(a.pack)
    else:expand(a.expand)
