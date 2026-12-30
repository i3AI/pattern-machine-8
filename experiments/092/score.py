from run import *
WINDOWS=dict(Before=(8,12),All=(12,32),Changed=(22,32),Early=(22,23),Late=(27,32))
PAIRS=[(0,k) for k in range(1,6)]+[(4,1),(4,5),(1,5)]
counts=np.eye(16)[np.random.default_rng(892).integers(16,size=(20000,16))].mean(1)
def interval(v):
    return [v.mean(),*np.percentile(counts@v,[2.5,97.5]),int(sum(v>0)),np.median(v),v.min(),int(SEEDS[v.argmin()])]
def group(k):
    xs=[read(i,'evidence') for i in range(k*4,k*4+4)]
    return {n:np.concatenate([x[n] for x in xs]) for n in xs[0]}
def scores(a):
    out={}
    for name in ['cost','effect','helperCost','totalLoss','zero']:
        x=a[name];q=dict(line=x.mean(0).tolist())
        for window,(l,r) in WINDOWS.items():
            v=x[:,l:r].mean(1)
            raw=dict(raw=v.tolist(),mean=v.mean(0).tolist())
            if name in ('cost','effect'):
                for i,j in PAIRS:raw[NAMES[i]+'_'+NAMES[j]]=interval(v[:,j]-v[:,i])
            if name=='helperCost':
                for i,h in enumerate(['Effect','Sense']):raw[h+'_Idle']=interval(v[:,2]-v[:,i])
            if name=='totalLoss':
                for i,h in enumerate(['Effect','Sense']):raw[h+'_Zero']=interval(a['zero'][:,l:r,i].mean(1)-v[:,i])
            q[window]=raw
        out[name]=q
    delta=a['cost'][:,22:,5]-a['cost'][:,22:,0]
    out['cumulative']=(delta.mean(0).cumsum()/np.arange(1,11)).tolist()
    return out
if __name__=='__main__':
    z={l:{sc:scores(group(3*i+j)) for j,sc in enumerate(SCENES)} for i,l in enumerate(LABELS)}
    (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
    for l,v in z.items():
        for sc,q in v.items():
            print(l,sc,'Late absolute',np.round(q['cost']['Late']['mean'],4),'private saving',np.round(q['cost']['Late']['Return_Private'][:3],4))
            if sc=='Together':
                for metric,field in [('cost','Return_Idle'),('cost','Return_Sense'),('cost','Return_Hold'),('cost','Return_Shift'),('effect','Return_Private'),('helperCost','Effect_Idle'),('totalLoss','Effect_Zero')]:
                    print(metric,field,np.round(q[metric]['Late'][field][:3],5))
                print('time',np.round(q['cumulative'],4))
