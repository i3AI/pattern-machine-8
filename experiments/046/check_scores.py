from score import *


def verify():
    assert len(list((BASE/'runs').glob('*.npz')))==40
    d=json.loads((BASE/'summary.json').read_text())
    for case in CASES:
        items=[load(s,case) for s in SEEDS]
        for s,a in zip(SEEDS,items):
            assert a['seed']==s and a['case']==case
            assert all(np.isfinite(v).all() for k,v in a.items() if k!='case')
            for c in CONDITIONS:
                for k in ('Locked','Repair'):
                    assert np.all(a[c+'_'+k+'_links']==a['Direct_links'][-1])
                np.testing.assert_array_equal(a[c+'_Locked_loss'][0,:,0],a[c+'_Repair_loss'][0,:,0])
        for c in CONDITIONS:
            for name in SPLITS:
                agg=[]
                for a in items:
                    mask=config(int(a['seed']))['mask']
                    keep={'all':np.ones(N,bool),'designated':mask,'others':~mask}[name]
                    agg.append([a[c+'_'+m+'_loss'][:,keep].sum(1) for m in METHODS])
                costs=np.array(agg)
                for p,(b,e,k) in PHASES.items():
                    cost=costs[:,:,b:e].sum(2)
                    v=cost.sum(2) if k==2 else cost[:,:,k]
                    saved=1-v/v[:,0,None]
                    gain=1-v[:,8]/v[:,7]
                    z=d[case][c][name]['phase'][p]
                    np.testing.assert_allclose(z['values'],saved,atol=1e-12)
                    np.testing.assert_allclose(z['repairValues'],gain,atol=1e-12)
                    np.testing.assert_allclose(np.array(z['diff'])[:,0],((v-v[:,4,None])/v[:,0,None]).mean(0),atol=1e-12)
                    if p=='early' and name=='all':
                        for x,y in [*zip((saved[:,4,None]-saved).T,z['diff']),(gain,z['repair'])]:
                            lo,hi=np.percentile(x[BOOT].mean(1),[2.5,97.5])
                            np.testing.assert_allclose([x.mean(),lo,hi,(x>0).sum(),np.median(x),x.min(),SEEDS[x.argmin()]],y,atol=1e-12)
        print(case,'contrasts, controls and primary intervals verified')


if __name__=='__main__':verify()
