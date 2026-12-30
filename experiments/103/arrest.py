from run import *
import json
# Exploratory test of arrest. Examine complete interval chain after first release.
def analyze(i):
    k,n=cfg(i)
    a=np.unpackbits(load(i)['fire'][0],axis=0)
    dates=[np.flatnonzero(v) for v in a.T]
    last=max([0]+[int(v[1:][np.diff(v)<64].max(initial=0)) for v in dates])
    freeze=max(last,max(int(v[0]) for v in dates))
    assert freeze+128<T
    phase=np.array([v[-1]%64 for v in dates])
    np.testing.assert_array_equal(a[freeze+1:],(np.arange(freeze+1,T)[:,None]%64)==phase)
    advance=(phase-np.roll(phase,-1)-1)%64
    assert ((advance==0)|(advance>32)).all()
    return dict(last=last,lock=freeze,phase=phase.tolist(),seams=int((advance>32).sum()),shortened=sum(int(sum(np.diff(v)<64)) for v in dates))
if __name__=='__main__':
    records=[analyze(i) for i in range(36)]
    for j in range(3):
        z=records[j::3]
        for f in ('lock','seams','shortened'):
            q=[v[f] for v in z];print(cfg(j)[1],f,min(q),np.median(q),max(q))
    (BASE/'arrest.json').write_text(json.dumps(records)+'\n')
