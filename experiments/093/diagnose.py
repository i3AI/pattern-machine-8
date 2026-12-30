"""Exploratory projection onto simulator axes. No action or training path changes."""
from score import *
def diagnose(k):
    a=group(k)
    axes=a['axes'][:,-1]
    signals=a['signs'][:,F:,:2]
    coeff=a['maps'][:,:,[0,1,3,12]]
    component=np.einsum('stmk,skc->stmc',coeff,axes)*signals[:,:,None,:]
    for j in range(16):
        np.testing.assert_allclose(component[j],(coeff[j]@axes[j])*signals[j,:,None,:],rtol=1e-10,atol=1e-10)
    out={}
    for w in ('JointLate','ReturnLate','First'):
        x=component[:,WINDOWS[w]]
        out[w]={}
        for j,m in enumerate(('Joint','State','One','Given')):
            y=x[:,:,j]
            avg=y.mean((1,2))
            out[w][m]=dict(projection=stat(avg),byaxis=y.mean((0,1)).tolist(),
                         both=stat((y.min(-1)>0).mean(1)),raw=avg.tolist())
    return out
if __name__=='__main__':
    d={l:diagnose(k) for k,l in enumerate(LABELS)}
    (BASE/'diagnosis.json').write_text(json.dumps(d,allow_nan=False))
    for l,v in d.items():
        for w in ('JointLate','ReturnLate'):
            print(l,w,[(m,round(q['projection'][0],4),round(q['both'][0],3)) for m,q in v[w].items()])
