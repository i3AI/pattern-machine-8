"""Independent coverage checks, matched histories, causality and numerical reruns."""
from analyze import *
from experiment import run
from pm8.world import make,B
from pm8.unit import Unit
import sys
def raw(seed,a='anchor',variant='drift'):
    directory='runs' if variant=='drift' else 'diagnostic'
    return json.loads((base/directory/f'{seed}_{variant}_{a}.json').read_text())
def check():
    import copy
    x,r,p,_=make(80101)
    c=Unit('anchor')
    for i in range(6):
        sl=slice(i*B,(i+1)*B)
        a=x[sl,:2].reshape(B,-1);b=p(0,sl,x[sl,2])
        c.emit(a,b);c.update(a,b)
        assert len(c.x)<=4096
    clone=copy.deepcopy(c)
    z,y=c.emit(a,b)
    aa=a.copy();bb=b.copy()
    aa[605:]=.99;bb[605:]=-.99
    zz,yy=clone.emit(aa,bb)
    assert np.array_equal(z[:605],zz[:605]) and np.array_equal(y[:605],yy[:605])
    assert not np.array_equal(z[605:],zz[605:]) and len(np.unique(z))<=64
    print('Causal prefix, finite local buffer, quantization checked.')
    for seed in range(80100,80120):
        d={a:raw(seed,a) for a in arms}
        for a in arms:
            q=d[a]
            assert len(q)==96 and all(j==v['block'] for j,v in enumerate(q))
            assert all(np.isfinite([v['future'],*v['current']]).all() for v in q)
            for j in range(1,96):
                for k,g in enumerate(q[j]['gains']):
                    assert q[j]['picks'][k]==(np.argmax(g) if max(g)>=.02 else -1)
            if a in ('wire','anchorfreeze'):
                assert q[:21]==d['anchor'][:21]
                for v in q[21:24]:
                    assert v['example']==d['anchorfreeze'][v['block']]['example']
            if a=='anchorfreeze':assert all(v['picks']==q[20]['picks'] for v in q[20:])
        x,r,p,targets=make(seed)
        for j in range(96):
            t=j*B+800
            for model in d.values():
                v=model[j]
                assert np.array_equal(x[t],v['example'][0]) and np.array_equal(targets[2][t+12],v['example'][3])
                for k in range(3):
                    assert np.mean(r[k][j*B:(j+1)*B]==v['picks'][k])==v['correct'][k]
        if '--primary' not in sys.argv:
            o=raw(seed,variant='ordered');f=raw(seed,variant='forced');s=raw(seed,variant='static')
            assert o[:24]==d['anchor'][:24] and s[:44]==d['anchor'][:44]
            for u,v in zip(o,f):
                assert u['example'][1][:2]==v['example'][1][:2]
                if v['block']>0:assert v['correct'][2]==1.
    print('All seeds, sample targets, route choices, matched controls verified.')
if __name__=='__main__':
    if '--rerun' in sys.argv:
        for a,s in [('anchor',80116),('wire',80100),('anchorfreeze',80100),('recent',80100)]:
            v=run(s,a);r=raw(s,a)
            np.testing.assert_allclose([j['future'] for j in v],[j['future'] for j in r],atol=1e-7)
            assert all(i['picks']==j['picks'] for i,j in zip(v,r))
            print(s,a,'reproduced')
    else:check()
