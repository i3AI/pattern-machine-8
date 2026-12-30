"""Exploratory attribution of the offset contribution using already issued corrections."""
from score import *


def explain(a):
    x=np.lib.stride_tricks.sliding_window_view(a['raw'][:,0].reshape(T,24,64).astype(float),4,axis=2)[:,:,:57].mean(2)
    diff=x[256:]-x[255:-1]
    shift=(a['beta'][256:,:,3]*diff).sum(2)
    bias=a['offset'][256:,:,0]
    e=a['intercept'][256:,:24]
    sums=a['sums'][256:]
    terms=np.stack([bias*(2*e-bias),2*shift*(e-bias),-shift**2],2)
    ref=lambda j:(sums[:,:,j,0]+sums[:,:,j,2])/57
    np.testing.assert_allclose(terms.sum(2),ref(0)**2-ref(5)**2,atol=1e-10)
    cost=(sums[:,:,0,1]+sums[:,:,0,3]).reshape(-1,2,12).sum((0,2))
    return 57*terms.reshape(-1,2,12,3).sum((0,2))/cost[:,None]


if __name__=='__main__':
    d=json.loads((BASE/'summary.json').read_text())
    v=np.stack([explain(load(s)) for s in SEEDS])
    for j,c in enumerate(CASES):
        np.testing.assert_allclose(v[:,j].sum(1),np.array(d[c]['late']['offset']['values'])[:,5],atol=1e-10)
        print(c,v[:,j].mean(0)*100)
    (BASE/'diagnostic.json').write_text(json.dumps(dict(values=v.tolist(),mean=v.mean(0).tolist()),indent=1)+'\n')
