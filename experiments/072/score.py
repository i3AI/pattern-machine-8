from run import *
import json
weights=np.eye(16)[np.random.default_rng(872).integers(16,size=(20000,16))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(weights@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def summary(x,names):
    return dict(raw=x.tolist(),stats={m:stat(x[:,i]) for i,m in enumerate(names)},
                diff={m+'-Compose':stat(x[:,i]-x[:,0]) for i,m in enumerate(names) if i})
def windows(lim):
    j=np.arange(N)
    k=np.searchsorted(lim,j,side='right')-1
    out=dict(Lifetime=j>=0,Before=j<T,Singles=(j<T)&(ORDER[k]>0))
    for group,flag in [('Joint',(k>=7)&(k<=10)),('X',k==11),('D',k==12),('A',k==13)]:
        out[group]=flag
        out[group+'Start']=flag&(j<lim[k]+32)
        out[group+'Early']=flag&(j<lim[k]+128)
        out[group+'Late']=flag&(j>=lim[k+1]-128)
    return out
def score(p,c):
    r=[load(s,p,c) for s in SEEDS]
    out={};values={}
    for a in r:
        for key,mask in windows(a['limits']).items():values.setdefault(key,[]).append(a['loss'][mask].mean(0))
    for name,rows_ in values.items():
        for i,label in enumerate(['Cost','MSE','Energy']):out[name+label]=summary(np.stack(rows_)[:,:,i],NAMES)
    probes=np.stack([a['probe_loss'] for a in r]).mean(2)
    for i,kind in enumerate(['JointTest','OtherTest']):
        for label,j in [('First',slice(1)),('Next',slice(1,8)),('Late',slice(8,32)),('',slice(32))]:
            for l,metric in enumerate(['Cost','MSE','Energy']):
                out[kind+label+metric]=summary(probes[:,i,j,:,l].mean(1),PROBES)
    win=probes[:,:,:,:,0].mean(2)
    lift=win[:,:,2]-win[:,:,0]
    out['Specific']=stat(lift[:,0]-lift[:,1])
    last=np.array(out['ALateCost']['raw'])
    out['Tolerance']=stat(1.05*last[:,5]-last[:,0])
    for name in ['Known','Parts']:
        out['Idle-'+name]=stat(win[:,0,6]-win[:,0,PROBES.index(name)])
    out['curve']=probes.mean(0).tolist()
    out['admissions']=[[(a['admitted'][:T//32]>=0).sum(0).tolist(),(a['admitted']>=0).sum(0).tolist()] for a in r]
    out['width']=[int(np.linalg.matrix_rank(a['P'])) for a in r]
    # Magnitude of combination, measured on the two branch families.
    out['mass']=np.stack([np.abs(a['probe_weights']).sum(-1).mean((1,2)) for a in r]).tolist()
    return out
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==64
    data={}
    for p,c in JOBS:
        r=data[c+str(p)]=score(p,c)
        print(c,p,*PROBES)
        def show(k):print(k,*[round(x[0],4) for x in r[k]['stats'].values()])
        for k in ['JointTestCost','JointTestFirstCost','JointTestNextCost','JointTestLateCost','JointTestMSE','OtherTestCost']:show(k)
        for name in ['Specific','Idle-Known','Idle-Parts','Tolerance']:print(name,np.round(r[name][:4],5))
        print(*NAMES)
        for k in ['Lifetime','Before','JointStart','JointEarly','JointLate','XStart','XLate','DLate','ALate']:show(k+'Cost')
        for k in ['JointTestCost','JointTestMSE','JointStartCost','LifetimeCost','ALateCost','DLateCost']:
            print(k,'lower',*[round(x[1],4) for x in r[k]['diff'].values()])
        print(np.mean(r['admissions'],0),np.mean(r['mass'],0))
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False))
