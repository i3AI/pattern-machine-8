from score import *


def diagnostic(a):
    cfg=setup(int(a['seed']))
    own=np.arange(N)
    out=[]
    for t in range(2,CUT,2):
        u=t//2
        links=a['practice_links'][u]
        offers=sample(own,links[:,:2],cfg['ranks'][u])
        np.testing.assert_array_equal(offers[:,0],links[:,2])
        raw=a['raw'][t-1,:,-32:].astype(float)
        x=describe(raw,raw[offers])
        order=np.argsort(-x[:,:,9:].max(2),axis=1,kind='stable')
        out.append(np.column_stack([order[:,0]==0,order[:,-1]==0,
                   (x[:,0]*a['practice_weights'][u]).sum(1),a['practice_gain'][t+1,:,2]]))
    z=np.vstack(out)
    return [[len(b),*b[:,2:].mean(0).tolist()] for j in range(2) for b in [z[z[:,j]>0]]]


if __name__=='__main__':
    results={}
    for case in CASES:
        raw=np.array([diagnostic(load(s,case)) for s in SEEDS])
        d=results[case]=dict(raw=raw.tolist(),counts=raw[:,:,0].sum(0).tolist(),means=raw[:,:,1:].mean(0).tolist(),
            differences=[desc(x) for x in (raw[:,0,1:]-raw[:,1,1:]).T])
        print(case,d['counts'],d['means'],d['differences'])
    (BASE/'diagnostic.json').write_text(json.dumps(results,allow_nan=False,indent=1)+'\n')
