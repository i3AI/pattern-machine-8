from score import *


def audit():
    assert len(list((BASE/'runs').glob('*.npz')))==20
    d=json.loads((BASE/'summary.json').read_text())
    boot=np.random.default_rng(850).integers(20,size=(20000,20))
    def check(v,z):
        lo,hi=np.quantile(v[boot].mean(1),[.025,.975])
        np.testing.assert_allclose([v.mean(),lo,hi,(v>0).sum(),np.median(v),v.min(),SEEDS[v.argmin()]],z,atol=1e-10)
    def sums(s):
        with np.load(name(s)) as a:return a['sums']
    records=np.stack([sums(s) for s in SEEDS])
    assert records.shape==(20,384,2,24,12,4)
    for j,case in enumerate(CASES):
        r=d[case]
        for period,(b,e) in PHASES.items():
            x=records[:,b:e,j].copy()
            if b==0:x[:,:96,12:]=0
            if period=='entry' or period=='D':x[:,:,:12]=0
            if period=='C':x[:,:,12:]=0
            first=x[...,1].sum((1,2))
            rest=x[...,3].sum((1,2))
            offset=57*np.square((x[...,0]+x[...,2])/57).sum((1,2))
            total=first+rest
            for metric,cost in [('first',first),('rest',rest),('total',total),('offset',offset),('centered',total-offset)]:
                out=r[period][metric]
                v=(cost[:,:1]-cost)/(total[:,:1] if metric=='offset' else cost[:,:1])
                np.testing.assert_allclose(v,out['values'],atol=1e-10)
                if metric=='total' and period in ('life','entry','changed','late'):
                    for col,z in zip(v.T,out['summary'].values()):check(col,z)
                    for pair,z in out['diff'].items():
                        p,q=pair.split('-')
                        check(v[:,METHODS.index(p)]-v[:,METHODS.index(q)],z)
        print(case,'all savings and primary intervals verified')


if __name__=='__main__':audit()
