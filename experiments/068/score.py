from run import *
import json
WINDOWS=dict(Before=(G,J),Joint=(J,T),Original=(J,L),Rotated=(L,S),Switched=(S,H),Restored=(H,T),Return=(T,N),Gap=(J,T))
w=np.eye(16)[np.random.default_rng(868).integers(16,size=(20000,16))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(w@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def summarize(x):
    return dict(raw=x.tolist(),stats={m:stat(x[:,i]) for i,m in enumerate(NAMES)},
        diff={a+'-'+b:stat(x[:,i]-x[:,j]) for i,a in enumerate(NAMES) for j,b in enumerate(NAMES)
              if i!=j and (j in [0,3,4] or i==6)})
def score(p,c):
    records=[load(s,p,c) for s in SEEDS]
    loss=np.stack([r['loss'] for r in records])
    assert np.isfinite(loss).all()
    ext=[draw(s,p) for s in SEEDS]
    gap=np.stack([~a['mask'][J:T].all(-1) for a in ext])
    width=np.stack([np.linalg.norm(r['basis'],axis=1).sum(1).round() for r in records])
    span=[]
    for a,z in zip(ext,records):
        b=z['basis'].swapaxes(1,2)@a['motor']
        r=int(a['active'].sum()//2)
        span.append((b[:,:,:2*r]**2).sum(1).reshape(K,2,r).mean(2))
    span=np.stack(span)
    span[:,[3,4,5]]=1.0  # Exact full coverage by construction.
    out=dict(Width=summarize(width),SpanA=summarize(span[:,:,0]),SpanB=summarize(span[:,:,1]),
             curve=loss.mean(0).reshape(-1,64,K,6).mean(1).transpose(2,1,0).tolist())
    for window,(l,h) in WINDOWS.items():
        data=loss[:,l-G:h-G]
        if window=='Gap':data=data[gap].reshape(16,-1,K,6)
        for i,metric in enumerate(METRICS):out[window+metric]=summarize(data[:,:,:,i].mean(1))
    return out
def decisions(r):
    for m in ('Effects','Wide','Raw'):
        tests=[('BeforeA','Idle'),('ReturnA','Idle'),('JointJoint','Idle')]+[(key,b) for key in ('JointJoint','JointReadB') for b in ('First','Random')]
        if m=='Effects':tests+=[(k,b) for k in ('JointJoint','JointReadB') for b in ('Wide','Raw')]
        print(m,'misses',[(k,b) for k,b in tests if r[k]['diff'][b+'-'+m][1]<=0])
    print('Known margin',r['JointJoint']['diff']['Idle-Known'][:2])
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==64
    data={}
    for p,c in JOBS:
        r=data[c+str(p)]=score(p,c)
        print(c,p,*NAMES)
        for key in ['Width','SpanA','SpanB','BeforeA','JointJoint','JointA','JointB','JointReadB','ReturnA','GapJoint']:
            print(key,*[round(q[0],4) for q in r[key]['stats'].values()])
        decisions(r)
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False))
