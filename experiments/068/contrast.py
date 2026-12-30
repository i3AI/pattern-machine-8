from score import *
from counter import get
if __name__=='__main__':
    assert len(list((BASE/'fixed').glob('*.npz')))==64
    tab=json.loads((BASE/'summary.json').read_text())
    data={}
    for p,c in JOBS:
        k=c+str(p)
        actual=np.array(tab[k]['JointJoint']['raw'])
        x=np.stack([get(s,p,c)['loss'][J-G:T-G,:,2].mean(0) for s in SEEDS])
        diff=x[:,2]-x[:,0]-(actual[:,2]-actual[:,0])
        data[k]=dict(Fixed=summarize(x),Difference=stat(diff))
        print(k,np.round(x.mean(0),4),np.round(data[k]['Fixed']['diff']['Random-Effects'][:4],4),np.round(stat(diff)[:4],4))
    (BASE/'contrast.json').write_text(json.dumps(data,allow_nan=False))
