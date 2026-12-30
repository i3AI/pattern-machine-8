from precheck import *
import json
def verify(i):
    a=load(i);x=world(i);n=len(x[0]);t=cut(i);ns=n//2-1
    assert len(a['time'])==90 and (a['examples'][6]==0).all()
    assert all(np.isfinite(r).all() for r in a.values())
    close(x[a['time']],a['input']);close(x[a['time']+1],a['target'])
    for k,l in enumerate(a['time']):
        T=a['sampleT'][k];A,H=operators(T,n)
        total=a['examples'][1,k].copy()
        for j,(s,h) in enumerate(zip(layers(n),H)):
            term=h@a['terms'][k,s].ravel()
            total+=term
        close(total,a['examples'][0,k])
        close(a['examples'][1,k]+term,a['examples'][7,k])
    close(a['isolated'][:,-1],a['loss'][1]-a['loss'][7])
    assert a['gains'].min()>=0 and a['gains'].max()<=1
    out={}
    p,q=directions(i)
    for j in [0,2,12,13,14,15,16,17]:
        h=t[j+1];sl=slice(h//32-256,h//32);y=x[h-8191:h]
        losses=a['loss'][:,sl].sum(1)
        close(np.square(y).sum(),losses[6])
        z={'net':(losses[6]-losses)/8191,'diff':(losses-losses[0])/8191}
        Q=frames(i,j)[1]
        ax=a['axes'][:,sl,:2].sum((1,2))
        close(((y@Q.T)**2).sum(),ax[6])
        z['diff top']=(ax-ax[0])/16382
        z['diff complement']=z['diff']-2*z['diff top']
        if j>=15:
            Z=rng(i,j).normal(size=(49152,n))
            u=x[h-8192:h-1]@p.T;v=.5+.45*signs(i,j)[-8192:-1]
            close(y@q.T,u*v+np.sqrt(1-v**2)*(Z[-8191:]@q.T))
            z['cross']=sum(a['cross'][h//512-k] for k in range(1,17))/16
            z['overlap']=[a['isolated'][sl].sum()/8191-z['diff'][1]]
            if j!=16:
                null=np.mean(a['cross'][t[17]//512-16:t[17]//512],0)
                z['null']=z['cross']*(16-j)-abs(null)
                z['mean contrast']=[(z['cross'][0]-z['cross'][2])*(16-j)]
        out[VISITS[j]+' late']=z
    return out
def main():
    z=json.loads((BASE/'summary.json').read_text())
    ids=np.random.default_rng(925).choice(12,(20000,12))
    for s,n in enumerate([8,32,128]):
        rows=[verify(i) for i in range(s,36,3)]
        for w,d in rows[0].items():
            for k in d:
                for m,b in enumerate(np.array([r[w][k] for r in rows]).T):
                    ref=z[str(n)][w][k][m]
                    close(b,ref['values'])
                    close(np.quantile(b[ids].mean(1),[.025,.975]),[ref['lo'],ref['hi']])
                    close([b.mean(),np.median(b),b.min()],[ref['mean'],ref['median'],ref['worst']])
        print(n,'new laws and interventions, samples, physical gains, intervals and worlds verified',flush=True)
if __name__=='__main__':main()
