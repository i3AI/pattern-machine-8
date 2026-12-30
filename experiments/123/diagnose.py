"""Exploratory, after primary scores. No fits. Bound on the last site's response."""
from score import *
from precheck import operators,close
def diagnose(i):
    n=cfg(i)[1];p,q=directions(i);a=load(i);z=[]
    for j in (0,14,15,16,17):
        k=j*5+4
        A,H=operators(a['sampleT'][k],n)
        x=p@A[-1];y=q@H[-1]
        u=(x*x).sum(1);v=(y*y).sum(1)
        bound=np.sqrt(np.prod(u*v))
        frame=a['time'][k]//512
        actual=a['cross'][frame,3]
        if j>=15:
            assert abs(actual)<=bound+1e-9
        # For any fixed evidence and target frames, a unit-norm matrix and
        # multiplier <= 1, the cross term is bounded by the product of norms.
        z.append([u.mean(),v.mean(),bound])
    return z
out={}
for k,n in enumerate([8,32,128]):
    z=np.stack([diagnose(i) for i in range(k,36,3)])
    out[str(n)]={name:{key:stat(z[:,j,s]) for s,key in enumerate(['input','target','bound'])} for j,name in enumerate(['A','Reverse','Shared','Separate','Opposed'])}
    for j,r in out[str(n)].items():print(n,j,*[round(a['mean'],7) for a in r.values()])
(BASE/'diagnosis.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
