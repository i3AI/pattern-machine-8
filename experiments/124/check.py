from precheck import *
import json
def verify(i):
    a=load(i);x=world(i);n=len(x[0]);t=cut(i);ns=n//2-1
    assert len(a['time'])==115 and (a['examples'][6]==0).all()
    assert all(np.isfinite(r).all() for r in a.values())
    close(x[a['time']],a['input']);close(x[a['time']+1],a['target'])
    for k,l in enumerate(a['time']):
        T=a['sampleT'][0,k];A,H=operators(T,n)
        total=a['examples'][8,k].copy()
        for s,h in zip(layers(n),H):
            total+=h@a['terms'][k,s].ravel()
        close(total,a['examples'][0,k])
        j=k//5
        if j<18:continue
        p,q=frames(i,j)
        for m in range(5):
            A,H=dense(a['sampleT'][m,k],n)
            v=[]
            for d,h in [(p,A),(q,H)]:
                v.append(np.mean([np.linalg.norm(d[u]@h[u-3 if j>=21 else -1])**2 for u in (0,1)]))
            close(v,a['retained'][m,l//512])
    out={}
    for j in [0,2,12,13,14,15,16,17,18,19,20,21,22]:
        h=t[j+1];sl=slice(h//32-256,h//32);y=x[h-8191:h]
        losses=a['loss'][:,sl].sum(1)
        close(np.square(y).sum(),losses[6])
        z={'net':(losses[6]-losses)/8191,'diff':(losses-losses[0])/8191}
        p,q=frames(i,j)
        ax=a['axes'][:,sl,:2].sum((1,2))
        close(((y@q.T)**2).sum(),ax[6])
        z['diff top']=(ax-ax[0])/16382
        z['diff complement']=z['diff']-2*z['diff top']
        if j>=18:
            Z=rng(i,j).normal(size=(h-t[j],n))
            u=x[h-8192:h-1]@p.T
            close(y@q.T,u*.8*signs(i,j)[-8192:-1]+.6*(Z[-8191:]@q.T))
            z['input'],z['target']=a['retained'][:,h//512-16:h//512].mean(1).T
        if j in CHANGES:
            s=a['states'][:,sl].reshape(5,16,16,3)
            f=(signs(i,j)[-8192:]>0).reshape(16,16,32,2).mean(2)
            for key in ('half','root'):
                values=[]
                for m in range(5):
                    r=[]
                    for e in range(16):
                        for j0 in range(2):
                            z0=f[e,:,j0];v=s[m,e,:,2 if key=='root' else j0]
                            if np.ptp(z0)>0:r.append(abs(np.corrcoef(z0,v)[0,1]) if np.ptp(v)>0 else 0.)
                    assert len(r)
                    values.append(np.mean(r))
                z[key+' corr']=values
        out[VISITS[j]+' late']=z
    return out
def main():
    z=json.loads((BASE/'summary.json').read_text())
    ids=np.random.default_rng(926).choice(12,(20000,12))
    for s,n in enumerate([8,32,128]):
        rows=[verify(i) for i in range(s,36,3)]
        for w,d in rows[0].items():
            for k in d:
                for m,b in enumerate(np.array([r[w][k] for r in rows]).T):
                    ref=z[str(n)][w][k][m]
                    close(b,ref['values'])
                    close(np.quantile(b[ids].mean(1),[.025,.975]),[ref['lo'],ref['hi']])
                    close([b.mean(),np.median(b),b.min()],[ref['mean'],ref['median'],ref['worst']])
        print(n,'new laws, projections, correlations, samples, physical gains, intervals and worlds verified',flush=True)
if __name__=='__main__':main()
