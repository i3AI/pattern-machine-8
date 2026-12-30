from run import *
import json
windows=['Handoff','First','Later','Solo','Return','Late','Active']
labels=['Both','Drift','Ring']
weights=np.eye(16)[np.random.default_rng(870).integers(16,size=(20000,16))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(weights@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def summary(x):
    return dict(raw=x.tolist(),stats={m:stat(x[:,i]) for i,m in enumerate(NAMES)},
                diff={m+'-'+a:stat(x[:,i]-x[:,j]) for i,m in enumerate(NAMES) for j,a in enumerate(NAMES)
                      if (j==0 or j==7 or j==1) and i!=j})
def score(p,c):
    r=[load(s,p,c) for s in SEEDS]
    loss=np.stack([a['loss'] for a in r])
    assert np.isfinite(loss).all()
    fork=np.stack([a['fork'] for a in r])
    times=np.arange(N-G)
    live=(times[None]//32)%2==np.arange(2)[:,None]
    solo=live & (times<H-G)
    hand=solo & (times>=32) & (times%32<8)
    masks=[hand,hand&(times%32==0),solo&(times%32>=8),solo,np.broadcast_to(times>=H-G,solo.shape),np.broadcast_to(times>=(H+N)//2-G,solo.shape),solo | (times>=H-G)]
    out={}
    for body,label in enumerate(labels):
        for key,window in zip(windows,masks):
            m=window & ((np.arange(2)[:,None]==body-1) if body else True)
            val=loss[:,m].mean(1)
            for j,metric in enumerate(['Cost','Error']):
                out[label+key+metric]=summary(val[:,:,j])
            alt=fork[:,m].mean(1)
            if key in ('Later','Late') or (key=='Return' and label=='Ring'):
                np.testing.assert_allclose(alt,val[:,0,0],atol=1e-12,rtol=1e-12)
                alt=val[:,0,0]
            out[label+key+'Fork']=dict(raw=alt.tolist(),stats=stat(alt-val[:,0,0]),count=int(m.sum()))
    cost=np.array(out['BothHandoffCost']['raw'])
    out['tolerance']=stat(1.02*cost[:,1]-cost[:,0])
    out['width']=[(np.linalg.norm(q['basis'],axis=1)>0).sum(1).tolist() for q in r]
    out['links']=[q['r'][0].tolist() for q in r]
    out['noise']=[q['var'].tolist() for q in r]
    out['curve']=np.stack([loss[:,hand&(times%32==j)].mean((0,1)) for j in range(8)]).tolist()
    return out
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==64
    data={}
    for p,c in JOBS:
        r=data[c+str(p)]=score(p,c)
        print(c,p,*NAMES)
        for k in ['BothActiveCost','BothHandoffCost','BothFirstCost','DriftSoloCost','RingSoloCost','DriftReturnCost','RingReturnCost','DriftLateCost','RingLateCost']:
            print(k,*[round(x[0],4) for x in r[k]['stats'].values()])
        q=r['BothActiveCost']['diff']
        print('Active diff')
        for m in NAMES[1:]:
            print(m,np.round(q[m+'-Revised'][:4],5))
        print('Own vs Pair/Global',q['Pair-Own'][1],q['Global-Own'][1])
        print('Link',np.mean(np.abs(r['links']),0))
        print('Known vs Global/Idle',q['Global-Known'][1],q['Idle-Known'][1])
        for l in ['Revised','Own']:
            print(l,'idle margins',*[round(r[b+k+'Cost']['diff']['Idle-'+l][1],4) for b in ['Drift','Ring'] for k in ['Solo','Return']])
        for m in ['Own','Force']:
            print(m,'handoff',np.round(r['BothHandoffCost']['diff'][m+'-Revised'][:4],6))
        print('Tolerance',np.round(r['tolerance'][:4],6),'Fork',np.round(r['BothFirstFork']['stats'][:4],6))
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False))
