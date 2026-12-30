from audit import eq
from score import *

draws=np.random.default_rng(882).choice(12,(20000,12))
def verify(v,b):
    dist=v[draws].mean(1)
    eq(b,[np.mean(v),*np.quantile(dist,[.025,.975]),sum(v>0),np.median(v),v.min(),88200+np.argmin(v)])
def check_all():
    z,x=[json.loads((BASE/f).read_text()) for f in ['summary.json','diagnosis.json']]
    assert len(list((BASE/'runs').glob('*.npz')))==len(list((BASE/'scores').glob('*.json')))==24
    for n,d in CASES:
        k=key(n,d)
        docs=[json.loads(file(s,n).read_text())[k] for s in SEEDS]
        for q,w in z[k].items():
            rows=[u['rows'][q] for u in docs]
            for h in ['count','loss','contact']:
                v=np.stack([b[h] for b in rows])
                eq(v,w['raw'][h]);eq(v.mean(0),w['means'][h])
            for t,h in enumerate(['One','Two']):
                v=np.array(w['raw']['loss'])[:,t]
                for j,name in enumerate(METHODS[1:],1):verify(v[:,j]-v[:,0],w[h][name])
                verify(v[:,8]-v[:,7],w[h]['ToldLocal'])
        extras=[json.loads((BASE/'timing'/file(s,n).name).read_text())[k] for s in SEEDS]
        for label,b in x[k].items():
            assert [o[label]['count'] for o in extras]==b['count']
            if min(b['count']):
                v=np.array([o[label]['loss'] for o in extras])
                eq(v,b['raw']);eq(v.mean(0),b['means'])
                for i in range(3):verify(v[:,i+1]-v[:,0],b['stats'][i])
        print(k,'verified')
if __name__=='__main__':check_all()
