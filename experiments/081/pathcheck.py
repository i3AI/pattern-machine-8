from score import *
def subset(r):
    m=windows(r,1)['New'].copy()
    for j,(lo,hi) in enumerate(zip(r['edges'],r['edges'][1:])):
        if j<3 or j==9:continue
        for i,mode in enumerate(r['modes'][j]):
            neighbor=(i+(1 if r['perm'][i,mode]%2 else -1))%len(r['perm'])
            pair=r['modes'][:,[i,neighbor]]
            if np.any(np.all(pair[:j]==pair[j],axis=1)):
                m[lo:hi,i]=False
    return m
def extract(args):
    r=read(*args);mask=subset(r)
    assert mask.any()
    p=play(r,args[2])[1]
    cost=((p[:,mask]-r['x'][2:][mask])**2).mean(1)
    np.save(BASE/'paths'/file(*args).with_suffix('.npy').name,np.r_[mask.sum(),cost])
def collect_paths():
    result={}
    for c in CASES[1::2]:
        rows=np.array([np.load(BASE/'paths'/file(s,*c).with_suffix('.npy').name) for s in SEEDS])
        v=rows[:,1:]
        scores={NAMES[i]:stat(v[:,i]-v[:,0]) for i in [1,4,6,7]}
        result[key(*c)]=dict(count=rows[:,0].astype(int).tolist(),raw=v.tolist(),mean=v.mean(0).tolist(),stats=scores)
        print(key(*c),int(rows[:,0].sum()),np.round(np.array(list(scores.values()))[:,:3],5))
    (BASE/'paths.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:
        args=job(int(sys.argv[1]))
        if args[-1]:extract(args)
    else:collect_paths()
