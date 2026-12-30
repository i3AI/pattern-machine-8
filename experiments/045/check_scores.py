from score import *


def test():
    assert len(list((BASE/'runs').glob('*.npz')))==40
    results=json.loads((BASE/'summary.json').read_text())
    for case in CASES:
        items=[load(s,case) for s in SEEDS]
        for condition in ['Stable',*CONDITIONS]:
            first=condition=='Stable'
            prefix='' if first else condition+'_'
            for split in SPLITS:
                costs=[]
                for a in items:
                    mask=a['truth'][96]<0
                    keep={'all':np.ones(N,bool),'designated':mask,'others':~mask}[split]
                    costs.append([a[prefix+m+'_loss'][:,keep].sum(1) for m in METHODS])
                costs=np.array(costs)
                for p,(b,e,k) in ({'stable':(0,16,2)} if first else PHASES).items():
                    d=results[case][condition][split]['phase'][p]
                    loss=costs[:,:,b:e].sum(2)
                    val=loss[:,:,k] if k!=2 else loss[:,:,:2].sum(2)
                    r=1-val/val[:,0,None]
                    np.testing.assert_allclose(r,d['values'],atol=1e-12)
                    dif=(val-val[:,2,None])/val[:,0,None]
                    np.testing.assert_allclose(dif.mean(0),np.array(d['differences'])[:,0],atol=1e-12)
                    if k==2:
                        np.testing.assert_allclose((1-val/loss[:,0,2,None]).mean(0),np.array(d['vsPrivate'])[:,0],atol=1e-12)
                    if split=='all' and p=='early':
                        for method,x in enumerate((r[:,2,None]-r).T):
                            lo,hi=np.percentile(np.mean(x[BOOT],axis=1),[2.5,97.5])
                            z=d['differences'][method]
                            np.testing.assert_allclose([x.mean(),lo,hi,np.count_nonzero(x>0),np.median(x),x.min(),SEEDS[x.argmin()]],z,atol=1e-12)
        print(case,'all condition and phase contrasts, primary bootstrap verified')


if __name__=='__main__':test()
