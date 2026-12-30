"""Restore the dense action logs in the portable snapshot by exact replay.

Full records in the source project are never modified.
"""
import hashlib
from counter import *

def digest(cmd):
    return hashlib.sha256(np.ascontiguousarray(cmd).tobytes()).hexdigest()

def portable(z):
    return dict({k:v for k,v in z.items() if k!='cmd'},example_cmd=z['cmd'][z['ticks']-G],command_digest=digest(z['cmd']))

def restore(p,c,fixed):
    source=file if fixed else path
    def compact(s):
        with np.load(source(s,p,c)) as f:return 'cmd' not in f.files
    if not any(compact(s) for s in SEEDS):return
    for a in batch(p,c,True,fixed):
        s=a['seed']
        if not compact(s):continue
        name=source(s,p,c)
        with np.load(name) as f:
            check=portable(a)
            assert set(f.files)==set(check)
            for k,v in check.items():np.testing.assert_array_equal(f[k],v)
        tmp=name.with_suffix('.new.npz')
        np.savez_compressed(tmp,**a)
        tmp.replace(name)
    print(p,c,'restored','fixed' if fixed else 'primary',flush=True)
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for fixed in [False,True]:restore(p,c,fixed)
