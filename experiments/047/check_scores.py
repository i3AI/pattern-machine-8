from score import *


def check(v,stats):
    lo,hi=np.percentile(v[BOOT].mean(1),[2.5,97.5])
    np.testing.assert_allclose([np.mean(v),lo,hi,(v>0).sum(),np.median(v),min(v),SEEDS[v.argmin()]],stats,atol=1e-11)


def audit():
    d=json.loads((BASE/'summary.json').read_text())
    assert len(list((BASE/'runs').glob('*.npz')))==40
    for case in CASES:
        diag=json.loads((BASE/(case+'.json')).read_text())
        a=[load(s,case) for s in SEEDS]
        keep=np.array([config(s)['partner']!=np.arange(N) for s in SEEDS])
        for s,r in zip(SEEDS,a):
            assert int(r['seed'])==s and str(r['case'])==case
            for m in METHODS:
                assert np.all(r['Frozen_'+m+'_links']==r['Live_Direct_links'][15])
                np.testing.assert_array_equal(r['Frozen_'+m+'_loss'][0,:,0],r['Frozen_Direct_loss'][0,:,0])
                if m.startswith('Veto'):
                    for mode in MODES:
                        assert not np.any((r[mode+'_'+m+'_pair']==config(s)['partner'])&keep[s-SEEDS.start])
        for u,mode in enumerate(MODES):
            start=80+16*u
            record=d[case][mode]
            for split,mask in zip(SPLITS,[np.ones_like(keep),keep,~keep]):
                paths=np.array([[r[mode+'_'+m+'_loss'][:,take].sum(1) for m in METHODS] for r,take in zip(a,mask)])
                row=record[split]
                gaps=[]
                for p,(b,e,k) in PHASES.items():
                    if b<start:continue
                    sums=paths[:,:,b-start:e-start].sum(2)
                    y=sums.sum(2) if k==2 else sums[:,:,k]
                    out=row['phase'][p]
                    v=1-y/y[:,:1]
                    np.testing.assert_allclose(v,out['values'],atol=1e-11)
                    if p in ('early','late'):gaps.append(v[:,2]-v[:,5])
                    if p=='mixed':
                        for col,z in zip(v.T,out['summary']):check(col,z)
                        for (i,j),z in zip(PAIRS,out['diff']):check(v[:,i]-v[:,j],z)
                        if split=='all':np.testing.assert_allclose(v,np.array(diag['values'])[:,u].sum(2),atol=1e-11)
                check(gaps[1]-gaps[0],row['gapChange'])
            print(case,mode,'validated')


if __name__=='__main__':audit()
