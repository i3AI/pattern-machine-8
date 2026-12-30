from score import *
def read(s,p,c):
    with np.load(BASE/'diagnostic'/path(s,p,c).name) as r:return r['alternative']
def explain(p,c):
    values={}
    for s in SEEDS:
        r=load(s,p,c)
        alt=read(s,p,c)
        delta=(alt-r['loss'][:,[0,2],:2])*np.array([1,-1])[None,:,None]
        for name,mask in windows(r['limits']).items():
            pair=delta[mask].mean(0)
            for i,m in enumerate(['Compose','Whole']):
                for j,key in enumerate(['Cost','MSE']):
                    values.setdefault(name+key+m,[]).append(pair[i,j])
    return {k:dict(raw=v,stats=stat(np.array(v))) for k,v in values.items()}
if __name__=='__main__':
    assert len(list((BASE/'diagnostic').glob('*.npz')))==64
    data={}
    for p,c in JOBS:
        z=data[c+str(p)]=explain(p,c)
        print(p,c)
        for key in ['Lifetime','JointStart','JointLate','XStart','XLate']:
            print(key,*[np.round(z[key+k+m]['stats'][:3],4).tolist() for k in ['Cost','MSE'] for m in ['Compose','Whole']])
    (BASE/'extra.json').write_text(json.dumps(data,allow_nan=False))
