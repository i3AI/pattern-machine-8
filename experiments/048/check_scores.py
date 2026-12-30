from score import *


def audit():
    assert len(list((BASE/'runs').glob('*.npz')))==20
    d=json.loads((BASE/'summary.json').read_text())
    boot=np.random.default_rng(848).integers(20,size=(20000,20))
    def check(v,z):
        lo,hi=np.quantile(v[boot].mean(1),[.025,.975])
        np.testing.assert_allclose([v.mean(),lo,hi,(v>0).sum(),np.median(v),v.min(),SEEDS[v.argmin()]],z,atol=1e-10)
    def sums(s):
        with np.load(name(s)) as a:return a['sums']
    records=np.stack([sums(s) for s in SEEDS])
    assert records.shape==(20,384,24,12,4)
    for j,case in enumerate(CASES):
        r=d[case]
        gap=[]
        for period,(b,e) in PHASES.items():
            k=len(METHODS)-int(b<128)
            x=records[:,b:e,j*N:(j+1)*N,:k]
            first=x[...,1].sum((1,2))
            rest=x[...,3].sum((1,2))
            offset=57*np.square((x[...,0]+x[...,2])/57).sum((1,2))
            total=first+rest
            for metric,cost in [('first',first),('rest',rest),('total',total),('offset',offset),('centered',total-offset)]:
                out=r[period][metric]
                v=(cost[:,:1]-cost)/(total[:,:1] if metric=='offset' else cost[:,:1])
                if metric=='centered':v[:,1]=0
                np.testing.assert_allclose(v,out['values'],atol=1e-10)
                if period=='late':
                    for col,z in zip(v.T,out['summary'].values()):check(col,z)
                    for pair,z in out['diff'].items():
                        p,q=pair.split('-')
                        check(v[:,METHODS.index(p)]-v[:,METHODS.index(q)],z)
                if metric=='centered' and period in ('developing','late'):
                    gap.append(v[:,5]-v[:,6])
        check(gap[1]-gap[0],r['change'])
        print(case,'all savings and late intervals verified')


if __name__=='__main__':audit()
