from run import *
import json
WINDOWS=dict(Before=(G,L),Changed=(L,H),Immediate=(L,L+128),Settled=(H-512,H),Return=(H,N),Late=(N-512,N))
weights=np.eye(16)[np.random.default_rng(866).integers(16,size=(20000,16))].mean(axis=1)
def stat(x):
    return [x.mean(),*np.percentile(weights@x,[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),SEEDS[x.argmin()]]
def summarize(x):
    return dict(raw=x.tolist(),stats={m:stat(x[:,i]) for i,m in enumerate(MODELS)},
        diff={m+'-'+v:stat(x[:,i]-x[:,j]) for j,v in enumerate(MODELS[:6]) for i,m in enumerate(MODELS) if i!=j})
def score(d,c):
    rows=[load(s,d,c) for s in SEEDS]
    losses=np.stack([a['loss'] for a in rows])
    assert np.isfinite(losses).all()
    result=dict(curve=losses.mean(0).reshape(-1,64,9,4).mean(1).transpose(2,1,0).tolist())
    for win,(l,h) in WINDOWS.items():
        for i,k in enumerate(METRICS):
            result[win+k]=summarize(losses[:,l:h,:,i].mean(axis=1))
    return result
def decisions(r):
    tests=[('ChangedCost','Hold'),('ChangedCost','Idle'),('ChangedMatched','Hold'),
           ('SettledCost','Idle'),('LateCost','Idle'),('LateMatched','Idle')]
    for m in MODELS[:6]:
        fail=[k+' '+b for k,b in tests if r[k]['diff'][b+'-'+m][1]<=0]
        print(m,fail)
        others=[]
        if m.startswith('Joint'):others.extend(['Difference'+m[5:],'Direct'+m[5:]])
        if m.endswith(' Noise'):others.append(m[:-6])
        if others:print('  misses',[(k,b) for b in others for k in ('ChangedCost','ChangedMatched') if r[k]['diff'][b+'-'+m][1]<=0])
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==64
    data={}
    for d,c in JOBS:
        r=data[c+str(d)]=score(d,c)
        print(c,d,*MODELS)
        for k in ['BeforeCost','ChangedCost','ChangedMatched','ChangedMap','ImmediateCost','SettledCost','LateCost','LateMatched']:
            print(k,*[round(x[0],4) for x in r[k]['stats'].values()])
        decisions(r)
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False))
