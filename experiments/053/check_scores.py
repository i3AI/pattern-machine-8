from score import *


def audit():
    assert len(list((BASE/'runs').glob('*.npz')))==40
    d=json.loads((BASE/'summary.json').read_text())
    boot=np.random.default_rng(853).integers(20,size=(20000,20))
    def check(v,z):
        lo,hi=np.quantile(v[boot].mean(1),[.025,.975])
        np.testing.assert_allclose([v.mean(),lo,hi,(v>0).sum(),np.median(v),v.min(),SEEDS[v.argmin()]],z,atol=1e-10)
    for c in CASES:
        rows={k:[] for k in PHASES}
        curves=[]
        for s in SEEDS:
            a=load(s,c)
            factual=a['trace'].mean(2)
            loss=(a['goal'][:,None]-factual)**2
            curves.append(loss.reshape(48,64,P).sum(1))
            alternatives=np.square(a['goal'][:,None,None]-a['outcomes'])
            best=alternatives.min(2)
            effect=a['outcomes'][:,:5,1:]-a['outcomes'][:,:5,0,None]
            e=a['pred'][:,:5,1:]-a['pred'][:,:5,0,None]-effect
            contact=np.stack([(a['line'][:,None]+8==a['fastlinks' if p==1 else 'slowlinks'][:,p]).any(1)
                              for p in range(4)]+[np.ones(D,bool)],1)
            for k,(i,j) in PHASES.items():
                y=loss[i:j].sum(0)
                use=(a['choice'][i:j].astype(int)-1)%4==a['line'][i:j,None]
                use&=a['choice'][i:j]>0
                err=(e[i:j]**2).mean((0,2))
                null=(effect[i:j]**2).mean((0,2))
                r=dict(loss=y/(j-i),skill=(y[5]-y)/y[5],gap=(loss[i:j]-best[i:j]).mean(0),
                       best=(abs(loss[i:j]-best[i:j])<1e-12).mean(0),use=use.mean(0),
                       contact=contact[i:j].mean(0),effect=err,null=null,gain=null-err)
                for key,parts in [('internal',a['cost'][:1]),('external',a['cost'][1:])]:
                    costs=parts[:,i:j].mean((0,1))
                    r[key]=(costs[1]-costs)/costs[1]
                rows[k].append(r)
        v=np.array(curves)
        np.testing.assert_allclose((1-v/v[:,:,5:6]).mean(0).T,d[c]['curve'],atol=1e-12)
        for k,r in rows.items():
            for key in r[0]:
                v=np.array([z[key] for z in r])
                if key=='skill':
                    np.testing.assert_allclose(d[c][k]['values'],v,atol=1e-10)
                    for name,x in zip(METHODS[1:],v.T[1:]):check(v[:,0]-x,d[c][k]['diff'][name])
                for col,z in zip(v.T,d[c][k][key].values()):check(col,z)
        print(c,'all metrics and paired intervals verified')


if __name__=='__main__':audit()
