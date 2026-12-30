from run import *
b=np.arange(128)
WINDOWS={'All':b>=0,'Novel':b%16<8,'First':b<8,'JointLate':(b%16>=4)&(b%16<8),
         'ReturnLate':b%16>=12,'Early':b%8<2}
pairs=[(0,k) for k in range(1,K)]+[(11,9),(11,10),(12,8),(1,8),(7,8),(3,8),(2,8),(4,8)]
counts=np.eye(16)[np.random.default_rng(893).integers(16,size=(20000,16))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(counts@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),int(SEEDS[x.argmin()])]
def group(k):
    runs=[read(i) for i in range(4*k,4*k+4)]
    return {name:np.concatenate([z[name] for z in runs]) for name in runs[0] if name not in ['actor','actions','raw','persistent','fast'] and not name.endswith('_sha')}
def score(a):
    result=dict(before=a['before'].tolist())
    for field in ['cost','effect','active']:
        v=a[field]
        met={'curve':v.mean(0).tolist()}
        for name,mask in WINDOWS.items():
            x=v[:,mask].mean(1)
            details=dict(raw=x.tolist(),mean=x.mean(0).tolist())
            if field!='active':
                for i,j in pairs:details[NAMES[i]+'_'+NAMES[j]]=stat(x[:,j]-x[:,i])
            met[name]=details
        result[field]=met
    h=a['hc'].mean(1)
    result['helpers']=dict(raw=h.tolist(),mean=h.mean(0).tolist(),saving=stat(h[:,1]-h[:,0]))
    return result
if __name__=='__main__':
    z={l:score(group(k)) for k,l in enumerate(LABELS)}
    (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
    for k,row in z.items():
        print(k,'helpers',np.round(row['helpers']['saving'][:3],4))
        for w in WINDOWS:print(w,np.round(row['cost'][w]['mean'],4))
