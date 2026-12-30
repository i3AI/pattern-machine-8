from score import *


def audit():
    assert len(list((BASE/'runs').glob('*.npz')))==20
    d=json.loads((BASE/'summary.json').read_text())
    boot=np.random.default_rng(851).integers(20,size=(20000,20))
    def check(v,z):
        lo,hi=np.quantile(v[boot].mean(1),[.025,.975])
        np.testing.assert_allclose([v.mean(),lo,hi,(v>0).sum(),np.median(v),v.min(),SEEDS[v.argmin()]],z,atol=1e-10)
    def sums(s):
        with np.load(name(s)) as a:return a['sums']
    records=np.stack([sums(s) for s in SEEDS])
    assert records.shape==(20,384,2,2,24,11,4)
    for i,path in enumerate(PATHS):
      for j,case in enumerate(CASES):
        r=d[path][case]
        for period,(b,e) in PHASES.items():
            methods=METHODS if b>=256 else METHODS[:8]
            x=records[:,b:e,i,j,:,:len(methods)].copy()
            if 'anchor' in period:x[:,:,12:]=0
            else:x[:,:,:12]=0
            first=x[...,1].sum((1,2))
            rest=x[...,3].sum((1,2))
            offset=57*np.square((x[...,0]+x[...,2])/57).sum((1,2))
            total=first+rest
            for metric,cost in [('first',first),('rest',rest),('total',total),('offset',offset),('centered',total-offset)]:
                out=r[period][metric]
                v=(cost[:,:1]-cost)/(total[:,:1] if metric=='offset' else cost[:,:1])
                np.testing.assert_allclose(v,out['values'],atol=1e-10)
                if metric=='total' and period in ('life','back','late'):
                    for col,z in zip(v.T,out['summary'].values()):check(col,z)
                    for pair,z in out['diff'].items():
                        p,q=pair.split('-')
                        check(v[:,METHODS.index(p)]-v[:,METHODS.index(q)],z)
        def load_choices(s):
            with np.load(name(s)) as a:return a['choice'][:,i,j,:,1:4]
        choices=np.stack([load_choices(seed) for seed in SEEDS])
        label=np.sum(choices[:,128:160,12:],(1,2))>192
        equal=(label[:,None,None,:]==choices)
        np.testing.assert_allclose(equal.mean((0,2)).T,r['use'])
        np.testing.assert_allclose(equal[:,:,12:].mean((0,2)).T,r['B'])
        print(path,case,'all savings and primary intervals verified')


if __name__=='__main__':audit()
