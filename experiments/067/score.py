from run import *
import json
WINDOWS=dict(Control=(G,N),Before=(G,L),Rotated=(L,S),Switched=(S,H),Returned=(H,N),Late=(N-512,N),
             Turn=(L,L+128),Change=(S,S+128),Reset=(H,H+128))
weights=np.eye(16)[np.random.default_rng(867).integers(16,size=(20000,16))].mean(axis=1)
def stat(x):
    return [x.mean(),*np.percentile(weights@x,[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),SEEDS[x.argmin()]]
def summarize(x,rich):
    # Keep every per-seed result. Contrasts concentrate on decision windows.
    return dict(raw=x.tolist(),stats={m:stat(x[:,i]) for i,m in enumerate(MODELS)},
        diff={m+'-'+v:stat(x[:,i]-x[:,j]) for j,v in enumerate(MODELS) for i,m in enumerate(MODELS)
              if rich and i!=j and (j==0 or i in [6,8])})
def score(d,c):
    records=[load(s,d,c) for s in SEEDS]
    loss=np.stack([a['loss'] for a in records])
    full=np.stack([a['mask'].all(1) for a in records])
    assert np.isfinite(loss).all()
    result=dict(curve=loss.mean(0).reshape(-1,64,K,3).mean(1).transpose(2,1,0).tolist())
    for win,(l,h) in WINDOWS.items():
        for phase,mask in [('',np.ones_like(full)),('Gap',~full),('Clear',full)]:
            valid=mask[:,l:h]
            assert len(set(valid.sum(1)))==1
            values=loss[:,l:h][valid].reshape(16,-1,K,3).mean(1)
            for j,metric in enumerate(METRICS):
                key=win+phase+metric
                result[key]=summarize(values[:,:,j],win in ['Control','Late'] or phase=='Gap' and j==0)
    return result
def decisions(r):
    for m in ['Return','Last','Add','Sensor','Blend','Full']:
        tests=[('ControlCost','Idle'),('LateCost','Idle')]
        if m!='Full':
            tests+=[('ControlGapCost','Current'),('ControlGapOwn','Current'),('ControlCost','Current'),('LateCommon','Idle')]
        print(m,[(k,b) for k,b in tests if r[k]['diff'][b+'-'+m][1]<=0])
    for m in MODELS[1:6]:
        print(m+'-Return',*[np.round(r[k]['diff'][m+'-Return'][:3],4).tolist() for k in ('ControlGapCost','ControlCost')])
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==64
    data={}
    for d,c in JOBS:
        r=data[c+str(d)]=score(d,c)
        print(c,d,*MODELS)
        for k in ['ControlCost','ControlGapCost','ControlGapOwn','ControlClearCost','RotatedGapCost','SwitchedGapCost','LateCommon']:
            print(k,*[round(x[0],4) for x in r[k]['stats'].values()])
        decisions(r)
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False))
