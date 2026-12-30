from audit import eq
from score import *
draws=np.random.default_rng(883).choice(12,(20000,12))
def verify(v,b):
    dist=v[draws].mean(1)
    eq(b,[np.mean(v),*np.quantile(dist,[.025,.975]),sum(v>0),np.median(v),v.min(),88300+np.argmin(v)])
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
                verify(v[:,8]-v[:,6],w[h]['ToldLocal'])
        cost=np.stack([np.load(BASE/'bridge'/path(s,n).name)['loss'][:,d] for s in SEEDS])
        eq(x[k]['raw'],cost)
        raw=np.array(z[k]['Life']['raw']['loss'])
        for j in range(2):
            for i,label in [(0,'BridgeTranslate'),(3,'AgeBridge'),(8,'BridgeLocal')]:
                verify((raw[:,j,i]-cost[:,j])*(-1 if i==3 else 1),x[k][label][j])
            eq(x[k]['BridgeTranslate'][j][0]+x[k]['AgeBridge'][j][0],-z[k]['Life'][['One','Two'][j]]['Age'][0])
        print(k,'verified')
if __name__=='__main__':check_all()
