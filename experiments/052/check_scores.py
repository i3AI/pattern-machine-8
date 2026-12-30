from score import *


def audit():
    assert len(list((BASE/'runs').glob('*.npz')))==80
    d=json.loads((BASE/'summary.json').read_text())
    boot=np.random.default_rng(852).integers(20,size=(20000,20))
    def check(v,z):
        lo,hi=np.quantile(v[boot].mean(1),[.025,.975])
        np.testing.assert_allclose([v.mean(),lo,hi,(v>0).sum(),np.median(v),v.min(),SEEDS[v.argmin()]],z,atol=1e-10)
    for c in CASES:
        for n in SIZES:
            r=d[c+str(n)]
            values=[]
            peers=[]
            for i,s in enumerate(SEEDS):
                a=load(s,c,n)
                assert a['obs'].shape==(n,288,len(METHODS))
                counts=a['events'][:,-1]
                np.testing.assert_allclose([sum(counts.astype(int))/n,min(counts),max(counts)],r['counts'][i])
                if n==36:
                    small=load(s,c,12)
                    np.testing.assert_array_equal(small['raw'][np.argsort(small['order'])],a['raw'][np.argsort(a['order'])[:12]])
                grp=a['order']//4
                contacts=[]
                for k in ['fastlinks','upper','regular','fixed']:
                    num={'fastlinks':[T]*n,'regular':[1151]*n}.get(k,counts)
                    hit=total=0
                    for j,m in enumerate(num):
                        links=a[k][j,np.arange(64,m)//32,:2]
                        hit+=np.sum(grp[links]==grp[j])
                        total+=links.size
                    contacts.append(hit/total)
                peers.append(contacts)
                values.append([a['clean' if p=='signal' else 'obs'][:,b//32:e//32].sum((0,1)) for p,(b,e) in PHASES.items()])
            for v,z in zip(np.array(peers).T,r['contacts']):check(v,z)
            for i,p in enumerate(PHASES):
                y=np.array(values)[:,i]
                z=(y[:,:1]-y)/y[:,:1]
                np.testing.assert_allclose(z,r[p]['values'],atol=1e-10)
                for col,k in enumerate(METHODS):check(z[:,col],r[p]['summary'][k])
                for k,v in r[p]['diff'].items():
                    u,w=k.split('-')
                    check(z[:,METHODS.index(u)]-z[:,METHODS.index(w)],v)
            print(c,n,'scores, exposure and contacts verified')


if __name__=='__main__':audit()
