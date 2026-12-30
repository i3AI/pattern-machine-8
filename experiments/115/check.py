from precheck import *
import json
def rawflat(x,pair):
    n=x.shape[1];W=np.zeros((n,n+1));out=[]
    mask=np.arange(n)[:,None]//2==np.arange(n)[None,:]//2
    for t in range(0,len(x)-1,B):
        a=np.column_stack((x[t:t+B],np.ones(B)))
        p=a@W.T;out.append(p)
        G=(x[t+1:t+B+1]-p).T@a
        if pair:G[:,:-1]*=mask
        W+=.12*np.clip(G/(B if pair else max(n,B)),-1,1)
    return np.concatenate(out)
def verify(i):
    x,w,theta=world(i);n=len(w);c=cut(i);a=load(i)
    assert np.isfinite(x).all() and a['identity'].max()<1.e-11
    times=a['time']
    eq=np.testing.assert_array_equal
    for j in (0,2,4,7):
        l,h=c[j:j+2]
        src=basis(theta[l//B,:-2,0]);dest=basis(theta[l//B,:-2,1])
        d=x[l+1:h]@dest.T;v=x[l:h-1]@src.T
        g=rng(i,j).normal(size=(8192,n))
        close(x[l],g[0]);close(d[:,-1]-.8*v[:,-2],.6*g[1:,-1])
        close(d[:,-2]+.8*v[:,-1],.6*g[1:,-2])
        for r,sl in enumerate(layers(n)):
            rho=-.8 if r%2 else (.08 if j==7 else .8)
            close(d[:,sl]-rho*v[:,sl],np.sqrt(1-rho**2)*g[1:,sl])
    true=basis(theta[0,:-2,1])[-2:]
    origin=basis(theta[0,:-2,0])[-2:]
    mask=np.ones(c[-1]);mask[c[1:]-1]=0
    for tag in ['','cut']:
        assert np.min(a[tag+'loss'])>=0
    rows=[]
    for m in range(10):
        if m<8:
            maps=a['maps'][m]
            if m==7:eq(maps[:-1,:,3:],theta)
            if m<6:eq(maps[0],w)
            for b in np.unique(times//B):
                ix=np.where(times//B==b)[0]
                z,A=independent(x[times[ix]],maps[b])
                close(z@A,a['examples'][m,ix]);close(independent(x[times[ix]],maps[b],True)[0]@A,a['cutexamples'][m,ix])
            p=[];q=[]
            for b in range(192,256):
                l=b*B;v=maps[b];z,A=independent(x[l:l+B],v)
                p.append(z@A);src=basis(v[:-2,3])[-2:]
                close(((origin*src).sum(1)**2).mean(),a['source'][m,b])
                z[:,-2:]-=(x[l:l+B]@src.T)[:,::-1]*v[-2:,[1,0]].diagonal()
                q.append(z@A)
                close(((true*A[-2:]).sum(1)**2).mean(),a['alignment'][m,b])
            p=np.concatenate(p);q=np.concatenate(q)
            close((((q[:-1]-x[6145:8192])@true.T)**2).sum(),a['cuttop'][m,192:256].sum(),1.e-8)
        else:
            y=rawflat(x,m==8)
            close(y[times],a['examples'][m],1.e-8)
            close((((y-x[1:])**2).sum(1)*mask).reshape(-1,B).sum(1),a['loss'][m],1.e-8)
            p=y[6144:8192]
        d=p[:-1]-x[6145:8192];v=((d@true.T)**2).mean()
        close(v,a['top'][m,192:256].sum()/(2*2047))
        close((d*d).mean(),a['loss'][m,192:256].sum()/(n*2047))
        rows.append(v)
    return rows
def main():
    z=json.loads((BASE/'summary.json').read_text())
    idx=np.random.default_rng(924).choice(12,(20000,12))
    groups=[]
    for j in range(3):
        groups.append(np.array([verify(i) for i in range(j,36,3)]))
        print('Checked',cfg(j)[1],flush=True)
    for n,a in zip(['8','32','128','growth'],groups+[groups[-1]-groups[0]]):
        for m in range(10):
            for k,b in [('top',a[:,m]),('diff top',a[:,m]-a[:,0])]:
                r=z[n]['A late'][k][m]
                close(r['values'],b)
                close([r['mean'],r['lo'],r['hi']],[b.mean(),*np.percentile(b[idx].mean(1),[2.5,97.5])])
    print('Paired primary errors and intervals matched')
if __name__=='__main__':main()
