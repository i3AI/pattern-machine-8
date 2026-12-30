"""Exploratory, held-map causal impulse responses. No update or refit."""
from score import *

def taps(v):
    # Input projections as rows back to individual sensors within each half.
    n=v.shape[-2];g=np.ones((*v.shape[:-2],2));r=g*0;s=g.copy()
    for sl in reversed(list(layers(n))):
        a=v[...,sl,3];t=v[...,sl,5];c=np.cos(t)
        def expand(z):
            return np.stack([z*np.cos(a),z*np.sin(a)],axis=-1).reshape(*z.shape[:-1],-1)
        g,r=expand(g*c),expand(r*c+g*np.sin(t)**2)
        s=expand(s)
    return tuple(z.reshape(*v.shape[:-2],2,n//2) for z in (g,r,s))
def impulses(x,w):
    h=np.zeros(len(w))
    for tick in range(2):
        u=x if tick==0 else x*0
        for sl in layers(len(w)):
            a=w[sl,3];t=w[sl,5]
            y=u[::2]*np.cos(a)+u[1::2]*np.sin(a)
            u=np.cos(t)*y+np.sin(t)*h[sl]
            h[sl]=np.sin(t)*y-np.cos(t)*h[sl]
        yield u
def detailtap(i):
    k,n=cfg(i);a=load(i);p=frames(i)[0].sum(0).reshape(2,n//2)
    maps=a['maps'][[0,1,2,3,4,7],:64]
    g,r,s=taps(maps);d=delayed(i,0)
    for row in range(len(maps)):
        v=maps[row,53]
        z=np.arange(n)/n
        for m,y in zip([g,r],impulses(z,v)):
            np.testing.assert_allclose((m[row,53]*z.reshape(2,-1)).sum(-1),y,atol=1e-12)
    ans={}
    for name,j,f in [('slow',d,r),('fast',1-d,g)]:
        ans[name]={}
        for tag,z in [('tap power',(f[:,:,j]**2).sum(-1)),
                      ('tap match',((f[:,:,j]*p[j]).sum(-1))**2),
                      ('spatial match',((s[:,:,j]*p[j]).sum(-1))**2)]:
            ans[name][tag]=z[:,48:64].mean(1)
    return ans
if __name__=='__main__':
    out={}
    for j,n in enumerate([8,32,128]):
        rows=[detailtap(i) for i in range(j,36,3)]
        out[n]={}
        for name in ['fast','slow']:
            out[n][name]={}
            for k in rows[0][name]:
                a=np.stack([row[name][k] for row in rows])
                out[n][name][k]={NAMES[m]:stat(z) for m,z in zip([0,1,2,3,4,7],a.T)}
                print(n,name,k,np.round(a.mean(0),6))
    (BASE/'impulse.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
